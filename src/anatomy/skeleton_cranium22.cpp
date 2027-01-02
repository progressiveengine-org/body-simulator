// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton_cranium22.h"
#include "core/parallel_for.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace bs::anatomy {

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct Vec3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
  Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
};

Vec3 cross(const Vec3& a, const Vec3& b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
float length(const Vec3& a) { return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z); }
Vec3 normalize(const Vec3& a) {
  const float l = length(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : Vec3{0.0f, 1.0f, 0.0f};
}

struct HeadFrame {
  Vec3 ctr{};
  Vec3 half{0.070f, 0.076f, 0.096f};
};

HeadFrame compute_head_frame(const ProceduralBoneMesh& hd) {
  HeadFrame f{};
  const size_t nv = hd.positions.size() / 3u;
  if (nv == 0u) return f;

  // Deterministic fixed-chunk parallel min/max reduction (1T == 8T bit-exact).
  const size_t n_chunks = std::max<size_t>(1u, std::min<size_t>(32u, (nv + 4095u) / 4096u));
  const size_t chunk_sz = (nv + n_chunks - 1u) / n_chunks;
  std::vector<Vec3> c_mn(n_chunks, {1e9f, 1e9f, 1e9f});
  std::vector<Vec3> c_mx(n_chunks, {-1e9f, -1e9f, -1e9f});
  bs::parallel_for(0u, n_chunks, [&](size_t ci) {
    const size_t vb = ci * chunk_sz;
    const size_t ve = std::min(nv, vb + chunk_sz);
    Vec3 lmn{1e9f, 1e9f, 1e9f}, lmx{-1e9f, -1e9f, -1e9f};
    for (size_t i = vb; i < ve; ++i) {
      const float x = hd.positions[i * 3u + 0u];
      const float y = hd.positions[i * 3u + 1u];
      const float z = hd.positions[i * 3u + 2u];
      lmn.x = std::min(lmn.x, x); lmx.x = std::max(lmx.x, x);
      lmn.y = std::min(lmn.y, y); lmx.y = std::max(lmx.y, y);
      lmn.z = std::min(lmn.z, z); lmx.z = std::max(lmx.z, z);
    }
    c_mn[ci] = lmn;
    c_mx[ci] = lmx;
  }, 1u);

  Vec3 mn{1e9f, 1e9f, 1e9f}, mx{-1e9f, -1e9f, -1e9f};
  for (size_t ci = 0u; ci < n_chunks; ++ci) {
    mn.x = std::min(mn.x, c_mn[ci].x); mx.x = std::max(mx.x, c_mx[ci].x);
    mn.y = std::min(mn.y, c_mn[ci].y); mx.y = std::max(mx.y, c_mx[ci].y);
    mn.z = std::min(mn.z, c_mn[ci].z); mx.z = std::max(mx.z, c_mx[ci].z);
  }
  f.ctr = (mn + mx) * 0.5f;
  // Anchor coronal midline X directly to the live anterior nasal bridge peak (uy in [0.34, 0.44]) so
  // internal nasal-septal bones (Vomer, Ethmoid, Lacrimal_L/R, Conchae) NEVER drift toward an orbit!
  const float y_span = std::max(0.08f, mx.y - mn.y);
  const float init_ctr_x = f.ctr.x;
  std::vector<float> c_nz(n_chunks, -1e9f);
  std::vector<float> c_nx(n_chunks, init_ctr_x);
  bs::parallel_for(0u, n_chunks, [&](size_t ci) {
    const size_t vb = ci * chunk_sz;
    const size_t ve = std::min(nv, vb + chunk_sz);
    float lz = -1e9f, lx = init_ctr_x;
    for (size_t i = vb; i < ve; ++i) {
      const float x = hd.positions[i * 3u + 0u];
      const float y = hd.positions[i * 3u + 1u];
      const float z = hd.positions[i * 3u + 2u];
      const float uy = (y - mn.y) / y_span;
      if (uy >= 0.34f && uy <= 0.44f && std::fabs(x - init_ctr_x) < 0.028f && z > lz) {
        lz = z;
        lx = x;
      }
    }
    c_nz[ci] = lz;
    c_nx[ci] = lx;
  }, 1u);

  float nose_z = -1e9f, nose_x = f.ctr.x;
  for (size_t ci = 0u; ci < n_chunks; ++ci) {
    if (c_nz[ci] > nose_z) {
      nose_z = c_nz[ci];
      nose_x = c_nx[ci];
    }
  }
  if (nose_z > -1e8f) {
    f.ctr.x = nose_x;
  }
  f.half = {std::max(0.5f * (mx.x - mn.x), 0.04f),
            std::max(0.5f * (mx.y - mn.y), 0.04f),
            std::max(0.5f * (mx.z - mn.z), 0.05f)};
  return f;
}

/// Evaluates canonical anatomical suture manifolds in normalized Head coordinates (ux, uy, uz in [-1, +1]).
/// Returns (CranialBoneId, min_suture_distance_norm).
std::pair<CranialBoneId, float> classify_head_vertex(float ux, float uy, float uz) noexcept {
  const float ax = std::fabs(ux);
  const bool is_left = (ux >= 0.0f);

  // Subtle biological serration wave along cranial vault sutures
  const float ser_cor = 0.014f * std::sin(uy * 26.0f + ax * 14.0f);
  const float ser_lam = 0.015f * std::sin(ax * 28.0f + uy * 12.0f);
  const float ser_sag = 0.014f * std::sin(uz * 34.0f);

  // Key suture boundary surfaces calibrated on OpenSkeleton 102-adult CT skull landmarks:
  // 1. Coronal suture: Bregma (uy=+0.96, uz=+0.08) -> Pterion (ax=0.86, uy=+0.10, uz=+0.34)
  const float z_coronal = 0.08f + (0.96f - uy) * 0.30f + ser_cor;
  // 2. Lambdoid suture: Lambda (uy=+0.46, uz=-0.84) -> Asterion (ax=0.78, uy=-0.38, uz=-0.50)
  const float z_lambdoid = -0.84f + (0.46f - uy) * 0.42f + ax * 0.14f + ser_lam;
  // 3. Squamosal suture arch (Temporal squama superior margin)
  const float y_squamosal = 0.18f - 0.85f * (uz + 0.10f) * (uz + 0.10f) - 0.15f * std::max(0.0f, 0.72f - ax);

  float min_d = 1.0f;
  // Vault suture distances for serrated AO rendering
  if (uy > -0.10f) {
    min_d = std::min(min_d, std::fabs(uz - z_coronal));
    if (uz < z_coronal && uz > z_lambdoid && uy > y_squamosal) {
      min_d = std::min(min_d, std::fabs(ux - ser_sag));
    }
    if (uy < 0.56f && uz < -0.35f) {
      min_d = std::min(min_d, std::fabs(uz - z_lambdoid));
    }
    if (ax > 0.55f && uz > -0.52f && uz < 0.28f) {
      min_d = std::min(min_d, std::fabs(uy - y_squamosal));
    }
  }

  // Posterior skull & cranial base (Occipital bone: squama + foramen magnum + clivus)
  if (uz < z_lambdoid || (uy < -0.46f && uz < -0.12f && ax < 0.46f)) {
    return {CranialBoneId::Occipital, min_d};
  }

  // Facial / Anterior midface region (anterior to coronal plane & inferior to supraorbital ridge)
  const float y_fronto_facial = (ax < 0.22f) ? -0.02f : ((ax < 0.56f) ? -0.09f : -0.13f);
  if (uz > 0.16f && uy < y_fronto_facial) {
    // Paired Nasal bones: narrow anterior nasal bridge at top of piriform aperture
    if (ax < 0.17f && uz > 0.68f && uy > -0.34f) {
      return {is_left ? CranialBoneId::NasalL : CranialBoneId::NasalR, min_d};
    }
    // Lacrimal bones: medial orbital wall immediately posterior to frontal process of maxilla
    if (ax > 0.13f && ax < 0.29f && uz > 0.44f && uz < 0.64f && uy > -0.32f && uy < -0.08f) {
      return {is_left ? CranialBoneId::LacrimalL : CranialBoneId::LacrimalR, min_d};
    }
    // Vomer: thin posteroinferior midline nasal septum
    if (ax < 0.08f && uz > 0.16f && uz < 0.52f && uy > -0.58f && uy < -0.26f) {
      return {CranialBoneId::Vomer, min_d};
    }
    // Ethmoid: superior nasal septum + medial orbital/cribriform region
    if (ax < 0.26f && uz > 0.24f && uz < 0.60f && uy >= -0.26f && uy < -0.02f) {
      return {CranialBoneId::Ethmoid, min_d};
    }
    // Inferior Nasal Conchae: inferior lateral nasal wall scrolls
    if (ax > 0.11f && ax < 0.27f && uz > 0.34f && uz < 0.64f && uy > -0.56f && uy < -0.34f) {
      return {is_left ? CranialBoneId::InferiorNasalConchaL : CranialBoneId::InferiorNasalConchaR, min_d};
    }
    // Palatine bones: posterior 1/3 of hard palate & perpendicular nasal wall
    if (ax < 0.36f && uz > 0.16f && uz < 0.42f && uy <= -0.50f) {
      return {is_left ? CranialBoneId::PalatineL : CranialBoneId::PalatineR, min_d};
    }
    // Zygomatic bones: prominent lateral cheekbones & anterior zygomatic arch
    if (ax > 0.52f && uz > 0.14f && uy > -0.62f) {
      return {is_left ? CranialBoneId::ZygomaticL : CranialBoneId::ZygomaticR, min_d};
    }
    // Sphenoid greater wing / pterygoid plates behind maxilla & zygoma
    if (uz < 0.34f && ax < 0.72f) {
      return {CranialBoneId::Sphenoid, min_d};
    }
    // Maxillae: anterior midface, orbital floor, alveolar arch & anterior hard palate
    return {is_left ? CranialBoneId::MaxillaL : CranialBoneId::MaxillaR, min_d};
  }

  // Anterior cranial vault (Frontal bone)
  if (uz >= z_coronal) {
    return {CranialBoneId::Frontal, min_d};
  }

  // Central cranial base & pterion sphenoid wedge (Sphenoid bone)
  if (uy < -0.24f && uz >= -0.14f && uz < 0.26f && ax < 0.58f) {
    return {CranialBoneId::Sphenoid, min_d};
  }
  if (ax > 0.58f && uz > 0.16f && uz < z_coronal && uy < 0.14f && uy > -0.38f) {
    return {CranialBoneId::Sphenoid, min_d};
  }

  // Lateral skull & petrous temporal region (Temporal L / R)
  if (uy < y_squamosal && uz >= z_lambdoid && uz <= 0.22f) {
    return {is_left ? CranialBoneId::TemporalL : CranialBoneId::TemporalR, min_d};
  }

  // Superior lateral vault (Parietal L / R)
  return {is_left ? CranialBoneId::ParietalL : CranialBoneId::ParietalR, min_d};
}

void recompute_mesh_normals(ProceduralBoneMesh& m, uint8_t default_ao = 230u) {
  const size_t nv = m.positions.size() / 3u;
  const size_t nt = m.indices.size() / 3u;
  if (m.vertex_ao.size() != nv) m.vertex_ao.assign(nv, default_ao);
  if (nv >= 2048u && nt >= 2048u) {
    // Deterministic parallel face-normal + ascending-triangle CSR gather (1T == 8T bit-exact).
    m.normals.resize(nv * 3u);
    std::vector<Vec3> face_norms(nt);
    bs::parallel_for_range(0u, nt, [&](size_t tb, size_t te) {
      for (size_t t = tb; t < te; ++t) {
        const uint32_t i0 = m.indices[t * 3u + 0u];
        const uint32_t i1 = m.indices[t * 3u + 1u];
        const uint32_t i2 = m.indices[t * 3u + 2u];
        if (i0 >= nv || i1 >= nv || i2 >= nv) {
          face_norms[t] = {0.0f, 0.0f, 0.0f};
          continue;
        }
        const Vec3 a{m.positions[i0 * 3u], m.positions[i0 * 3u + 1u], m.positions[i0 * 3u + 2u]};
        const Vec3 b{m.positions[i1 * 3u], m.positions[i1 * 3u + 1u], m.positions[i1 * 3u + 2u]};
        const Vec3 c{m.positions[i2 * 3u], m.positions[i2 * 3u + 1u], m.positions[i2 * 3u + 2u]};
        face_norms[t] = cross(b - a, c - a);
      }
    }, 1024u);

    std::vector<uint32_t> off(nv + 1u, 0u);
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t i0 = m.indices[t * 3u + 0u];
      const uint32_t i1 = m.indices[t * 3u + 1u];
      const uint32_t i2 = m.indices[t * 3u + 2u];
      if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
      ++off[i0 + 1u];
      ++off[i1 + 1u];
      ++off[i2 + 1u];
    }
    for (size_t i = 0u; i < nv; ++i) off[i + 1u] += off[i];
    std::vector<uint32_t> v2t(off[nv]);
    std::vector<uint32_t> cursor = off;
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t i0 = m.indices[t * 3u + 0u];
      const uint32_t i1 = m.indices[t * 3u + 1u];
      const uint32_t i2 = m.indices[t * 3u + 2u];
      if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
      const uint32_t tid = static_cast<uint32_t>(t);
      v2t[cursor[i0]++] = tid;
      v2t[cursor[i1]++] = tid;
      v2t[cursor[i2]++] = tid;
    }

    bs::parallel_for_range(0u, nv, [&](size_t vb, size_t ve) {
      for (size_t i = vb; i < ve; ++i) {
        Vec3 acc{};
        for (uint32_t k = off[i]; k < off[i + 1u]; ++k) {
          acc = acc + face_norms[v2t[k]];
        }
        const Vec3 n = normalize(acc);
        m.normals[i * 3u + 0u] = n.x;
        m.normals[i * 3u + 1u] = n.y;
        m.normals[i * 3u + 2u] = n.z;
      }
    }, 512u);
    return;
  }

  m.normals.assign(nv * 3u, 0.0f);
  for (size_t t = 0; t + 2 < m.indices.size(); t += 3u) {
    const uint32_t i0 = m.indices[t], i1 = m.indices[t + 1u], i2 = m.indices[t + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const Vec3 a{m.positions[i0 * 3u], m.positions[i0 * 3u + 1u], m.positions[i0 * 3u + 2u]};
    const Vec3 b{m.positions[i1 * 3u], m.positions[i1 * 3u + 1u], m.positions[i1 * 3u + 2u]};
    const Vec3 c{m.positions[i2 * 3u], m.positions[i2 * 3u + 1u], m.positions[i2 * 3u + 2u]};
    const Vec3 fn = cross(b - a, c - a);
    for (uint32_t k : {i0, i1, i2}) {
      m.normals[k * 3u + 0u] += fn.x;
      m.normals[k * 3u + 1u] += fn.y;
      m.normals[k * 3u + 2u] += fn.z;
    }
  }
  for (size_t i = 0; i < nv; ++i) {
    const Vec3 n = normalize({m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]});
    m.normals[i * 3u + 0u] = n.x;
    m.normals[i * 3u + 1u] = n.y;
    m.normals[i * 3u + 2u] = n.z;
  }
}

void append_box_plate(
    ProceduralBoneMesh& m, const Vec3& ctr, const Vec3& half,
    int nx = 4, int ny = 4, float bend_x = 0.0f, float bend_y = 0.0f, uint8_t ao = 228u) {
  // Watertight rounded anatomical bony plate / prism with strictly outward-facing normals
  const uint32_t base = static_cast<uint32_t>(m.positions.size() / 3u);
  const int rings = std::max(5, ny + 2);
  const int cols = std::max(10, nx * 2);
  for (int r = 0; r < rings; ++r) {
    const float v = static_cast<float>(r) / static_cast<float>(rings - 1);  // 0..1
    const float sy = (v - 0.5f) * 2.0f;
    // Smooth organic pillow dome rounding at top/bottom ends (no flat sharp cuts)
    const float dome = std::sqrt(std::max(0.08f, 1.0f - 0.72f * sy * sy));
    const float taper = (r == 0 || r == rings - 1) ? 0.52f : dome;
    for (int c = 0; c < cols; ++c) {
      const float th = (2.0f * kPi * static_cast<float>(c)) / static_cast<float>(cols);
      const float ct = std::cos(th), st = std::sin(th);
      const float ex = std::copysign(std::pow(std::fabs(ct), 0.78f), ct);
      const float ez = std::copysign(std::pow(std::fabs(st), 0.78f), st);
      const float px = ctr.x + ex * half.x * taper + bend_x * sy * sy;
      const float py = ctr.y + sy * half.y + bend_y * ex * ex;
      const float pz = ctr.z + ez * half.z * taper;
      m.positions.push_back(px);
      m.positions.push_back(py);
      m.positions.push_back(pz);
      m.vertex_ao.push_back(ao);
    }
  }
  for (int r = 0; r + 1 < rings; ++r) {
    for (int c = 0; c < cols; ++c) {
      const int cn = (c + 1) % cols;
      const uint32_t i0 = base + static_cast<uint32_t>(r * cols + c);
      const uint32_t i1 = base + static_cast<uint32_t>(r * cols + cn);
      const uint32_t i2 = base + static_cast<uint32_t>((r + 1) * cols + c);
      const uint32_t i3 = base + static_cast<uint32_t>((r + 1) * cols + cn);
      // Right-handed outward winding: T_r (+Y) x T_c (+Z at +X) = +X outward!
      m.indices.push_back(i0); m.indices.push_back(i2); m.indices.push_back(i1);
      m.indices.push_back(i1); m.indices.push_back(i2); m.indices.push_back(i3);
    }
  }
  // Outward-wound end caps
  const uint32_t c_bot = static_cast<uint32_t>(m.positions.size() / 3u);
  m.positions.push_back(ctr.x + bend_x); m.positions.push_back(ctr.y - half.y); m.positions.push_back(ctr.z);
  m.vertex_ao.push_back(ao);
  const uint32_t c_top = c_bot + 1u;
  m.positions.push_back(ctr.x + bend_x); m.positions.push_back(ctr.y + half.y); m.positions.push_back(ctr.z);
  m.vertex_ao.push_back(ao);
  for (int c = 0; c < cols; ++c) {
    const int cn = (c + 1) % cols;
    // Bottom cap: normal -Y (cross((+1,0,0), (0,0,+1)) = (0,-1,0))
    m.indices.push_back(c_bot); m.indices.push_back(base + static_cast<uint32_t>(c)); m.indices.push_back(base + static_cast<uint32_t>(cn));
    const uint32_t top_b = base + static_cast<uint32_t>((rings - 1) * cols);
    // Top cap: normal +Y (cross((0,0,+1), (+1,0,0)) = (0,+1,0))
    m.indices.push_back(c_top); m.indices.push_back(top_b + static_cast<uint32_t>(cn)); m.indices.push_back(top_b + static_cast<uint32_t>(c));
  }
}

void append_swept_wing(
    ProceduralBoneMesh& m, const Vec3& p0, const Vec3& p1, const Vec3& p2,
    float w0, float t0, float w2, float t2, int steps = 12, int cols = 14, uint8_t ao = 232u) {
  const uint32_t base = static_cast<uint32_t>(m.positions.size() / 3u);
  const size_t idx_start = m.indices.size();
  for (int i = 0; i < steps; ++i) {
    const float u = static_cast<float>(i) / static_cast<float>(steps - 1);
    const float om = 1.0f - u;
    const Vec3 pos = p0 * (om * om) + p1 * (2.0f * om * u) + p2 * (u * u);
    const Vec3 tang = normalize((p1 - p0) * (2.0f * om) + (p2 - p1) * (2.0f * u));
    const Vec3 ref = (std::fabs(tang.y) < 0.85f) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{0.0f, 0.0f, 1.0f};
    const Vec3 b1 = normalize(cross(tang, ref));
    const Vec3 b2 = cross(b1, tang);
    // Gently round end tips so wings have smooth cortical borders rather than chopped slabs
    const float tip_env = (i == 0 || i == steps - 1) ? 0.62f : 1.0f;
    const float w = (w0 * om + w2 * u) * tip_env;
    const float thk = (t0 * om + t2 * u) * tip_env;
    for (int c = 0; c < cols; ++c) {
      const float a = (2.0f * kPi * static_cast<float>(c)) / static_cast<float>(cols);
      const Vec3 q = pos + b1 * (std::cos(a) * w) + b2 * (std::sin(a) * thk);
      m.positions.push_back(q.x); m.positions.push_back(q.y); m.positions.push_back(q.z);
      m.vertex_ao.push_back(ao);
    }
  }
  for (int i = 0; i + 1 < steps; ++i) {
    for (int c = 0; c < cols; ++c) {
      const int cn = (c + 1) % cols;
      const uint32_t i0 = base + static_cast<uint32_t>(i * cols + c);
      const uint32_t i1 = base + static_cast<uint32_t>(i * cols + cn);
      const uint32_t i2 = base + static_cast<uint32_t>((i + 1) * cols + c);
      const uint32_t i3 = base + static_cast<uint32_t>((i + 1) * cols + cn);
      m.indices.push_back(i0); m.indices.push_back(i2); m.indices.push_back(i1);
      m.indices.push_back(i1); m.indices.push_back(i2); m.indices.push_back(i3);
    }
  }
  // Watertight rounded endcaps
  const uint32_t c0 = static_cast<uint32_t>(m.positions.size() / 3u);
  m.positions.push_back(p0.x); m.positions.push_back(p0.y); m.positions.push_back(p0.z);
  m.vertex_ao.push_back(ao);
  const uint32_t c1 = c0 + 1u;
  m.positions.push_back(p2.x); m.positions.push_back(p2.y); m.positions.push_back(p2.z);
  m.vertex_ao.push_back(ao);
  const uint32_t last_ring = base + static_cast<uint32_t>((steps - 1) * cols);
  for (int c = 0; c < cols; ++c) {
    const int cn = (c + 1) % cols;
    m.indices.push_back(c0); m.indices.push_back(base + static_cast<uint32_t>(c)); m.indices.push_back(base + static_cast<uint32_t>(cn));
    m.indices.push_back(c1); m.indices.push_back(last_ring + static_cast<uint32_t>(cn)); m.indices.push_back(last_ring + static_cast<uint32_t>(c));
  }
  // Guarantee strictly positive signed volume (outward normals regardless of sweep direction!)
  const Vec3 ctr = (p0 + p1 + p2) * (1.0f / 3.0f);
  double vol6 = 0.0;
  for (size_t t = idx_start; t + 2 < m.indices.size(); t += 3u) {
    const uint32_t ia = m.indices[t], ib = m.indices[t + 1u], ic = m.indices[t + 2u];
    const Vec3 a{m.positions[ia * 3u] - ctr.x, m.positions[ia * 3u + 1u] - ctr.y, m.positions[ia * 3u + 2u] - ctr.z};
    const Vec3 b{m.positions[ib * 3u] - ctr.x, m.positions[ib * 3u + 1u] - ctr.y, m.positions[ib * 3u + 2u] - ctr.z};
    const Vec3 c{m.positions[ic * 3u] - ctr.x, m.positions[ic * 3u + 1u] - ctr.y, m.positions[ic * 3u + 2u] - ctr.z};
    const Vec3 cr = cross(b, c);
    vol6 += static_cast<double>(a.x * cr.x + a.y * cr.y + a.z * cr.z);
  }
  if (vol6 < 0.0) {
    for (size_t t = idx_start; t + 2 < m.indices.size(); t += 3u) {
      std::swap(m.indices[t + 1u], m.indices[t + 2u]);
    }
  }
}

/// Anatomically complete Sphenoid ("bat/butterfly" cranial base keystone) anchored to CT Head frame.
ProceduralBoneMesh build_anatomical_sphenoid(const HeadFrame& hf) {
  ProceduralBoneMesh m;
  m.fma_id = "FMA:52736";
  m.name = "SphenoidBone";
  m.material = BoneMaterialKind::CorticalBone;
  m.hounsfield_units = 1380.0f;
  m.represented_bone_count = 1u;

  const float sx = hf.half.x / 0.070f;
  const float sy = hf.half.y / 0.076f;
  const float sz = hf.half.z / 0.096f;
  // Sella turcica center sits dead-center in middle cranial fossa (seated flush with CT endocranial floor!)
  const Vec3 body_c{hf.ctr.x, hf.ctr.y - 0.030f * sy, hf.ctr.z + 0.004f * sz};

  // 1. Sphenoid body (housing sphenoid sinus) + anterior/posterior walls of Sella Turcica + Dorsum Sellae
  append_box_plate(m, body_c + Vec3{0.0f, -0.0055f * sy, 0.0f}, {0.0108f * sx, 0.0062f * sy, 0.0108f * sz}, 7, 5, 0, 0, 224u);
  // Dorsum sellae + bilateral posterior clinoid processes (clean rounded backrest of Turkish saddle!)
  append_box_plate(m, body_c + Vec3{0.0f, 0.0042f * sy, -0.0080f * sz}, {0.0074f * sx, 0.0044f * sy, 0.0020f * sz}, 7, 5, 0, 0, 232u);
  // Tuberculum sellae (anterior pituitary fossa rim)
  append_box_plate(m, body_c + Vec3{0.0f, 0.0028f * sy, 0.0070f * sz}, {0.0070f * sx, 0.0028f * sy, 0.0020f * sz}, 7, 5, 0, 0, 232u);

  for (float sgn : {-1.0f, 1.0f}) {
    // 2. Lesser wings (alae minores) arching smoothly laterally along the sphenoid ridge (between anterior & middle fossae)
    append_swept_wing(m,
        body_c + Vec3{sgn * 0.005f * sx, 0.0048f * sy, 0.005f * sz},
        body_c + Vec3{sgn * 0.018f * sx, 0.0055f * sy, 0.009f * sz},
        body_c + Vec3{sgn * 0.032f * sx, 0.0058f * sy, 0.006f * sz},
        0.0038f * sz, 0.0014f * sy, 0.0014f * sz, 0.0009f * sy, 14, 14, 234u);
    // Anterior clinoid process (graceful medial-posterior spur overhanging optic canal)
    append_box_plate(m, body_c + Vec3{sgn * 0.0090f * sx, 0.0052f * sy, -0.001f * sz}, {0.0020f * sx, 0.0016f * sy, 0.0035f * sz}, 5, 4, 0, 0, 234u);
    // Posterior clinoid process tubercle
    append_box_plate(m, body_c + Vec3{sgn * 0.0068f * sx, 0.0074f * sy, -0.0078f * sz}, {0.0016f * sx, 0.0015f * sy, 0.0016f * sz}, 5, 4, 0, 0, 236u);

    // 3. Concave Greater wings (alae majores) cupped anatomically low inside the middle cranial fossa floor
    //    (submerged gently beneath the CT middle fossa surface so they complete isolated Sphenoid without slab clutter!)
    append_swept_wing(m,
        body_c + Vec3{sgn * 0.009f * sx, -0.0095f * sy, -0.001f * sz},
        body_c + Vec3{sgn * 0.025f * sx, -0.0115f * sy,  0.005f * sz},
        body_c + Vec3{sgn * 0.039f * sx, -0.0045f * sy,  0.010f * sz},
        0.0085f * sz, 0.0022f * sy, 0.0080f * sz, 0.0018f * sy, 16, 14, 230u);

    // 4. Descending Medial & Lateral Pterygoid Plates (iconic "legs" of the sphenoid beneath cranial base!)
    append_box_plate(m, body_c + Vec3{sgn * 0.0115f * sx, -0.023f * sy, 0.004f * sz},
                     {0.0020f * sx, 0.0145f * sy, 0.0062f * sz}, 5, 5, 0, 0, 224u);
    append_box_plate(m, body_c + Vec3{sgn * 0.0180f * sx, -0.022f * sy, 0.001f * sz},
                     {0.0022f * sx, 0.0138f * sy, 0.0080f * sz}, 5, 5, sgn * 0.0018f * sx, 0, 228u);
  }
  recompute_mesh_normals(m, 230u);
  return m;
}

/// Anatomically complete Ethmoid bone anchored to CT Head (crista galli 19.5 x 12.7 x 5.2 mm,
/// cribriform plate 22.2 mm per PMID:35543750, perpendicular plate & twin ethmoidal labyrinths).
ProceduralBoneMesh build_anatomical_ethmoid(const HeadFrame& hf) {
  ProceduralBoneMesh m;
  m.fma_id = "FMA:52740";
  m.name = "EthmoidBone";
  m.material = BoneMaterialKind::CorticalBone;
  m.hounsfield_units = 1120.0f;
  m.represented_bone_count = 1u;

  const float sx = hf.half.x / 0.070f;
  const float sy = hf.half.y / 0.076f;
  const float sz = hf.half.z / 0.096f;
  const Vec3 crib_c{hf.ctr.x, hf.ctr.y - 0.0165f * sy, hf.ctr.z + 0.036f * sz};

  // 1. Crista galli (slender shark-fin midline crest rising gracefully between the two olfactory bulbs!)
  append_box_plate(m, crib_c + Vec3{0.0f, 0.0052f * sy, 0.0015f * sz},
                   {0.0017f * sx, 0.0052f * sy, 0.0082f * sz}, 6, 6, 0, 0, 236u);
  // 2. Horizontal Cribriform plate (recessed cleanly flush in anterior fossa midline beneath olfactory bulbs!)
  append_box_plate(m, crib_c + Vec3{0.0f, -0.0012f * sy, 0.0f}, {0.0076f * sx, 0.0012f * sy, 0.0105f * sz}, 7, 4, 0, 0, 218u);
  // 3. Midline Perpendicular plate (superior nasal septum descending ~22 mm strictly below cribriform plate)
  append_box_plate(m, crib_c + Vec3{0.0f, -0.0135f * sy, 0.001f * sz},
                   {0.0012f * sx, 0.0115f * sy, 0.0115f * sz}, 5, 6, 0, 0, 228u);
  // 4. Twin Ethmoidal Labyrinths strictly sub-cribriform inside the nasal/medial-orbital compartment!
  for (float sgn : {-1.0f, 1.0f}) {
    append_box_plate(m, crib_c + Vec3{sgn * 0.0118f * sx, -0.0135f * sy, -0.001f * sz},
                     {0.0044f * sx, 0.0095f * sy, 0.0130f * sz}, 5, 6, 0, 0, 222u);
    // Scrolled middle nasal concha projecting medially into nasal cavity
    append_swept_wing(m,
        crib_c + Vec3{sgn * 0.0085f * sx, -0.016f * sy, 0.010f * sz},
        crib_c + Vec3{sgn * 0.0052f * sx, -0.021f * sy, -0.001f * sz},
        crib_c + Vec3{sgn * 0.0080f * sx, -0.019f * sy, -0.013f * sz},
        0.0020f * sx, 0.0038f * sy, 0.0016f * sx, 0.0030f * sy, 10, 10, 230u);
  }
  recompute_mesh_normals(m, 228u);
  return m;
}

/// Plow-shaped midline Vomer (posteroinferior nasal septum with superior bilateral vomerine alae).
ProceduralBoneMesh build_anatomical_vomer(const HeadFrame& hf) {
  ProceduralBoneMesh m;
  m.fma_id = "FMA:9710";
  m.name = "VomerBone";
  m.material = BoneMaterialKind::CorticalBone;
  m.hounsfield_units = 1180.0f;
  m.represented_bone_count = 1u;

  const float sx = hf.half.x / 0.070f;
  const float sy = hf.half.y / 0.076f;
  const float sz = hf.half.z / 0.096f;
  const Vec3 vc{hf.ctr.x, hf.ctr.y - 0.036f * sy, hf.ctr.z + 0.028f * sz};

  // Vertical plow-shaped septal blade
  append_box_plate(m, vc, {0.0012f * sx, 0.0125f * sy, 0.0165f * sz}, 5, 6, 0, 0, 232u);
  // Superior bilateral alae (wings articulating with sphenoid rostrum)
  for (float sgn : {-1.0f, 1.0f}) {
    append_swept_wing(m,
        vc + Vec3{0.0f, 0.010f * sy, -0.012f * sz},
        vc + Vec3{sgn * 0.0045f * sx, 0.0125f * sy, -0.010f * sz},
        vc + Vec3{sgn * 0.0075f * sx, 0.0110f * sy, -0.006f * sz},
        0.0042f * sz, 0.0014f * sy, 0.0024f * sz, 0.0011f * sy, 7, 8, 236u);
  }
  recompute_mesh_normals(m, 232u);
  return m;
}

/// L-shaped Palatine bone (posterior 1/3 hard palate horizontal plate + vertical perpendicular plate).
ProceduralBoneMesh build_anatomical_palatine(const HeadFrame& hf, bool is_left) {
  const float sgn = is_left ? 1.0f : -1.0f;
  ProceduralBoneMesh m;
  m.fma_id = "FMA:52745";
  m.name = is_left ? "Palatine_L" : "Palatine_R";
  m.material = BoneMaterialKind::CorticalBone;
  m.hounsfield_units = 1240.0f;
  m.represented_bone_count = 1u;

  const float sx = hf.half.x / 0.070f;
  const float sy = hf.half.y / 0.076f;
  const float sz = hf.half.z / 0.096f;
  const Vec3 pc{hf.ctr.x + sgn * 0.0085f * sx, hf.ctr.y - 0.049f * sy, hf.ctr.z + 0.025f * sz};

  // Horizontal plate (posterior hard palate)
  append_box_plate(m, pc, {0.0082f * sx, 0.0016f * sy, 0.0085f * sz}, 5, 4, 0, 0, 230u);
  // Perpendicular plate ascending along lateral nasal wall
  append_box_plate(m, pc + Vec3{sgn * 0.0075f * sx, 0.0135f * sy, -0.001f * sz},
                   {0.0015f * sx, 0.0135f * sy, 0.0082f * sz}, 4, 6, 0, 0, 232u);
  // Pyramidal process extending posterolaterally toward pterygoid notch
  append_box_plate(m, pc + Vec3{sgn * 0.0095f * sx, 0.002f * sy, -0.0075f * sz},
                   {0.0034f * sx, 0.0042f * sy, 0.0042f * sz}, 4, 4, 0, 0, 226u);
  recompute_mesh_normals(m, 230u);
  return m;
}

/// Delicate fingernail-shaped Lacrimal bone on anterior medial orbital wall (with posterior lacrimal crest).
ProceduralBoneMesh build_anatomical_lacrimal(const HeadFrame& hf, bool is_left) {
  const float sgn = is_left ? 1.0f : -1.0f;
  ProceduralBoneMesh m;
  m.fma_id = "FMA:52742";
  m.name = is_left ? "Lacrimal_L" : "Lacrimal_R";
  m.material = BoneMaterialKind::CorticalBone;
  m.hounsfield_units = 1140.0f;
  m.represented_bone_count = 1u;

  const float sx = hf.half.x / 0.070f;
  const float sy = hf.half.y / 0.076f;
  const float sz = hf.half.z / 0.096f;
  const Vec3 lc{hf.ctr.x + sgn * 0.0165f * sx, hf.ctr.y - 0.017f * sy, hf.ctr.z + 0.052f * sz};

  // Thin curved quadrilateral orbital plate (~16 mm tall x 10 mm AP x 1.2 mm thick)
  append_box_plate(m, lc, {0.0010f * sx, 0.0080f * sy, 0.0052f * sz}, 5, 6, sgn * 0.0012f * sx, 0, 234u);
  // Vertical posterior lacrimal crest bordering lacrimal fossa
  append_box_plate(m, lc + Vec3{sgn * 0.0014f * sx, 0.0f, -0.0010f * sz},
                   {0.0011f * sx, 0.0076f * sy, 0.0011f * sz}, 4, 5, 0, 0, 240u);
  recompute_mesh_normals(m, 234u);
  return m;
}

/// Scrolled seashell-shaped Inferior Nasal Concha along inferior lateral nasal wall.
ProceduralBoneMesh build_anatomical_inferior_concha(const HeadFrame& hf, bool is_left) {
  const float sgn = is_left ? 1.0f : -1.0f;
  ProceduralBoneMesh m;
  m.fma_id = "FMA:54736";
  m.name = is_left ? "InferiorNasalConcha_L" : "InferiorNasalConcha_R";
  m.material = BoneMaterialKind::CorticalBone;
  m.hounsfield_units = 1090.0f;
  m.represented_bone_count = 1u;

  const float sx = hf.half.x / 0.070f;
  const float sy = hf.half.y / 0.076f;
  const float sz = hf.half.z / 0.096f;
  const Vec3 ic{hf.ctr.x + sgn * 0.0115f * sx, hf.ctr.y - 0.039f * sy, hf.ctr.z + 0.044f * sz};

  // Curved scrolled turbinal body (~34 mm AP)
  append_swept_wing(m,
      ic + Vec3{sgn * 0.0020f * sx, -0.0015f * sy, 0.0165f * sz},
      ic + Vec3{-sgn * 0.0028f * sx, 0.0022f * sy, 0.000f * sz},
      ic + Vec3{sgn * 0.0015f * sx, -0.0025f * sy, -0.0170f * sz},
      0.0018f * sx, 0.0046f * sy, 0.0014f * sx, 0.0034f * sy, 12, 10, 230u);
  // Superior maxillary/ethmoidal attachment crest
  append_box_plate(m, ic + Vec3{sgn * 0.0026f * sx, 0.0045f * sy, 0.002f * sz},
                   {0.0011f * sx, 0.0036f * sy, 0.0090f * sz}, 4, 4, 0, 0, 224u);
  recompute_mesh_normals(m, 230u);
  return m;
}

std::vector<CranialBoneId> classify_all_head_vertices(
    const ProceduralBoneMesh& ref_m, const HeadFrame& ref_hf) {
  const size_t nv = ref_m.positions.size() / 3u;
  std::vector<CranialBoneId> vcls(nv);
  bs::parallel_for_range(0u, nv, [&](size_t vb, size_t ve) {
    for (size_t i = vb; i < ve; ++i) {
      const float ux = (ref_m.positions[i * 3u + 0u] - ref_hf.ctr.x) / ref_hf.half.x;
      const float uy = (ref_m.positions[i * 3u + 1u] - ref_hf.ctr.y) / ref_hf.half.y;
      const float uz = (ref_m.positions[i * 3u + 2u] - ref_hf.ctr.z) / ref_hf.half.z;
      vcls[i] = classify_head_vertex(ux, uy, uz).first;
    }
  }, 1024u);
  return vcls;
}

/// Fused single-pass parallel classification + suture AO computation (avoids copying the 5.5 MB CT Head mesh
/// and halves trigonometric suture evaluation when `ct_head` is its own mask reference!).
void compute_suture_ao_and_classify(
    const ProceduralBoneMesh& ct_head, const HeadFrame& hf, const BodyGenome& genome,
    std::vector<uint8_t>& out_ao, std::vector<CranialBoneId>* out_vcls_if_same) {
  const size_t nv = ct_head.positions.size() / 3u;
  if (ct_head.vertex_ao.size() == nv) out_ao = ct_head.vertex_ao;
  else out_ao.assign(nv, 228u);
  if (out_vcls_if_same) out_vcls_if_same->resize(nv);
  if (nv == 0u) return;

  const float suture_vis = static_cast<float>(1.0 - 0.72 * std::clamp((genome.age_years - 25.0) / 62.0, 0.0, 1.0));
  const bool apply_ao = (suture_vis > 0.05f);
  if (!apply_ao && !out_vcls_if_same) return;

  bs::parallel_for_range(0u, nv, [&](size_t vb, size_t ve) {
    for (size_t i = vb; i < ve; ++i) {
      const float ux = (ct_head.positions[i * 3u + 0u] - hf.ctr.x) / hf.half.x;
      const float uy = (ct_head.positions[i * 3u + 1u] - hf.ctr.y) / hf.half.y;
      const float uz = (ct_head.positions[i * 3u + 2u] - hf.ctr.z) / hf.half.z;
      const auto [cid, d] = classify_head_vertex(ux, uy, uz);
      if (out_vcls_if_same) (*out_vcls_if_same)[i] = cid;
      if (apply_ao && d < 0.011f) {
        const float g = (1.0f - d / 0.011f);
        const float darken = 1.0f - 0.07f * suture_vis * g * g;
        out_ao[i] = static_cast<uint8_t>(std::clamp(static_cast<float>(out_ao[i]) * darken, 72.0f, 255.0f));
      }
    }
  }, 2048u);
}

/// Extracts all CT Head triangles belonging to a specific CranialBoneId (preserving 100% CT morphing!)
/// using precomputed per-vertex classification, suture AO array, and optional pre-bucketed candidate triangles.
ProceduralBoneMesh extract_ct_head_subset_classified(
    const ProceduralBoneMesh& ct_head,
    const std::vector<uint8_t>& head_ao,
    const std::vector<CranialBoneId>& vcls,
    CranialBoneId want_id, const char* name, const char* fma_id,
    const std::vector<size_t>* pre_cand_tris = nullptr) {
  ProceduralBoneMesh out;
  out.fma_id = fma_id;
  out.name = name;
  out.material = BoneMaterialKind::CorticalBone;
  out.hounsfield_units = ct_head.hounsfield_units;
  out.represented_bone_count = 1u;

  const size_t nv = ct_head.positions.size() / 3u;
  if (nv == 0u) return out;

  // Collect candidate triangles strictly from `mask_ref` -> prune tiny detached shards (< 8% of largest island)
  // while guaranteeing 100% FIXED TOPOLOGY (`morph=1`) across Female / Male / Ages 18-95!
  std::vector<size_t> local_cand_tris;
  if (!pre_cand_tris) {
    const size_t nt = ct_head.indices.size() / 3u;
    if (nt >= 16384u) {
      const size_t n_chunks = std::min<size_t>(32u, (nt + 4095u) / 4096u);
      const size_t chunk_sz = (nt + n_chunks - 1u) / n_chunks;
      std::vector<std::vector<size_t>> c_tris(n_chunks);
      bs::parallel_for(0u, n_chunks, [&](size_t ci) {
        const size_t tb = ci * chunk_sz;
        const size_t te = std::min(nt, tb + chunk_sz);
        auto& dst = c_tris[ci];
        dst.reserve((te - tb) / 6u);
        for (size_t t = tb; t < te; ++t) {
          const size_t idx0 = t * 3u;
          const uint32_t i0 = ct_head.indices[idx0 + 0u];
          const uint32_t i1 = ct_head.indices[idx0 + 1u];
          const uint32_t i2 = ct_head.indices[idx0 + 2u];
          if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
          const int hits = (vcls[i0] == want_id) + (vcls[i1] == want_id) + (vcls[i2] == want_id);
          if (hits >= 2) dst.push_back(idx0);
        }
      }, 1u);
      size_t total_cand = 0u;
      for (const auto& ct : c_tris) total_cand += ct.size();
      local_cand_tris.reserve(total_cand);
      for (const auto& ct : c_tris) {
        local_cand_tris.insert(local_cand_tris.end(), ct.begin(), ct.end());
      }
    } else {
      local_cand_tris.reserve(ct_head.indices.size() / 18u);
      for (size_t t = 0u; t + 2u < ct_head.indices.size(); t += 3u) {
        const uint32_t i0 = ct_head.indices[t], i1 = ct_head.indices[t + 1u], i2 = ct_head.indices[t + 2u];
        if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
        const int hits = (vcls[i0] == want_id) + (vcls[i1] == want_id) + (vcls[i2] == want_id);
        if (hits >= 2) local_cand_tris.push_back(t);
      }
    }
  }
  const std::vector<size_t>& cand_tris = pre_cand_tris ? *pre_cand_tris : local_cand_tris;
  const size_t n_cand = cand_tris.size();
  std::vector<uint8_t> keep_cand(n_cand, 1u);
  constexpr uint32_t kInvalid = std::numeric_limits<uint32_t>::max();

  if (n_cand > 64u) {
    // Compact CSR vertex-to-candidate-triangle adjacency (zero hash maps / per-vertex heap allocations).
    std::vector<uint32_t> v_local(nv, kInvalid);
    std::vector<uint32_t> cand_lv(n_cand * 3u);
    std::vector<uint32_t> v_deg;
    v_deg.reserve(n_cand);
    uint32_t n_local = 0u;
    for (size_t ci = 0u; ci < n_cand; ++ci) {
      const size_t t = cand_tris[ci];
      for (size_t k = 0u; k < 3u; ++k) {
        const uint32_t orig = ct_head.indices[t + k];
        uint32_t lid = v_local[orig];
        if (lid == kInvalid) {
          lid = n_local++;
          v_local[orig] = lid;
          v_deg.push_back(0u);
        }
        ++v_deg[lid];
        cand_lv[ci * 3u + k] = lid;
      }
    }
    std::vector<uint32_t> v_off(static_cast<size_t>(n_local) + 1u, 0u);
    for (uint32_t li = 0u; li < n_local; ++li) v_off[li + 1u] = v_off[li] + v_deg[li];
    std::vector<uint32_t> v_tris(v_off[n_local]);
    std::vector<uint32_t> cursor = v_off;
    for (size_t ci = 0u; ci < n_cand; ++ci) {
      const uint32_t c32 = static_cast<uint32_t>(ci);
      v_tris[cursor[cand_lv[ci * 3u + 0u]]++] = c32;
      v_tris[cursor[cand_lv[ci * 3u + 1u]]++] = c32;
      v_tris[cursor[cand_lv[ci * 3u + 2u]]++] = c32;
    }

    std::vector<int> comp_id(n_cand, -1);
    std::vector<size_t> comp_sz;
    std::vector<uint32_t> q;
    q.reserve(n_cand);
    for (size_t ci = 0u; ci < n_cand; ++ci) {
      if (comp_id[ci] >= 0) continue;
      const int cid = static_cast<int>(comp_sz.size());
      q.clear();
      q.push_back(static_cast<uint32_t>(ci));
      comp_id[ci] = cid;
      size_t head_q = 0u;
      while (head_q < q.size()) {
        const size_t cur = q[head_q++];
        for (size_t k = 0u; k < 3u; ++k) {
          const uint32_t lid = cand_lv[cur * 3u + k];
          for (uint32_t e = v_off[lid]; e < v_off[lid + 1u]; ++e) {
            const uint32_t nxt = v_tris[e];
            if (comp_id[nxt] < 0) {
              comp_id[nxt] = cid;
              q.push_back(nxt);
            }
          }
        }
      }
      comp_sz.push_back(q.size());
    }
    size_t max_sz = 0u;
    for (size_t s : comp_sz) max_sz = std::max(max_sz, s);
    const size_t min_keep = std::max<size_t>(48u, max_sz / 12u);
    for (size_t ci = 0u; ci < n_cand; ++ci) {
      if (comp_sz[static_cast<size_t>(comp_id[ci])] < min_keep) keep_cand[ci] = 0u;
    }
  }

  // Iteratively prune protruding 1-triangle sawtooth "ears" (triangles with >= 2 open boundary edges)
  // strictly on the canonical `mask_ref` triangle list -> removes zigzag boundary teeth while keeping morph=1!
  if (n_cand > 0u) {
    auto ekey = [](uint32_t a, uint32_t b) -> uint64_t {
      const uint32_t lo = std::min(a, b), hi = std::max(a, b);
      return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
    };
    struct EdgeRef {
      uint64_t key;
      uint32_t tri_slot;
    };
    std::vector<EdgeRef> erefs;
    erefs.reserve(n_cand * 3u);
    for (size_t ci = 0u; ci < n_cand; ++ci) {
      if (!keep_cand[ci]) continue;
      const size_t t = cand_tris[ci];
      const uint32_t a = ct_head.indices[t], b = ct_head.indices[t + 1u], c = ct_head.indices[t + 2u];
      const uint32_t base_slot = static_cast<uint32_t>(ci * 3u);
      erefs.push_back({ekey(a, b), base_slot + 0u});
      erefs.push_back({ekey(b, c), base_slot + 1u});
      erefs.push_back({ekey(c, a), base_slot + 2u});
    }
    std::sort(erefs.begin(), erefs.end(), [](const EdgeRef& x, const EdgeRef& y) { return x.key < y.key; });
    std::vector<uint32_t> tri_edge_id(n_cand * 3u, 0u);
    std::vector<int> edge_cnt;
    edge_cnt.reserve(erefs.size() / 2u + 16u);
    for (size_t i = 0u; i < erefs.size(); ) {
      size_t j = i + 1u;
      while (j < erefs.size() && erefs[j].key == erefs[i].key) ++j;
      const uint32_t eid = static_cast<uint32_t>(edge_cnt.size());
      edge_cnt.push_back(static_cast<int>(j - i));
      for (size_t k = i; k < j; ++k) tri_edge_id[erefs[k].tri_slot] = eid;
      i = j;
    }
    std::vector<size_t> pass_remove;
    pass_remove.reserve(n_cand / 8u + 16u);
    for (int pass = 0; pass < 3; ++pass) {
      pass_remove.clear();
      for (size_t ci = 0u; ci < n_cand; ++ci) {
        if (!keep_cand[ci]) continue;
        const int b_edges = (edge_cnt[tri_edge_id[ci * 3u + 0u]] == 1 ? 1 : 0) +
                            (edge_cnt[tri_edge_id[ci * 3u + 1u]] == 1 ? 1 : 0) +
                            (edge_cnt[tri_edge_id[ci * 3u + 2u]] == 1 ? 1 : 0);
        if (b_edges >= 2) pass_remove.push_back(ci);
      }
      if (pass_remove.empty()) break;
      for (size_t ci : pass_remove) {
        keep_cand[ci] = 0u;
        --edge_cnt[tri_edge_id[ci * 3u + 0u]];
        --edge_cnt[tri_edge_id[ci * 3u + 1u]];
        --edge_cnt[tri_edge_id[ci * 3u + 2u]];
      }
    }
  }

  std::vector<uint32_t> remap(nv, kInvalid);
  const bool has_ao = (head_ao.size() == nv);
  const bool has_norm = (ct_head.normals.size() == nv * 3u);
  out.indices.reserve(n_cand * 3u);
  for (size_t ci = 0u; ci < n_cand; ++ci) {
    if (!keep_cand[ci]) continue;
    const size_t t = cand_tris[ci];
    const uint32_t i0 = ct_head.indices[t], i1 = ct_head.indices[t + 1u], i2 = ct_head.indices[t + 2u];
    for (uint32_t orig : {i0, i1, i2}) {
      uint32_t nid = remap[orig];
      if (nid == kInvalid) {
        nid = static_cast<uint32_t>(out.positions.size() / 3u);
        remap[orig] = nid;
        out.positions.push_back(ct_head.positions[orig * 3u + 0u]);
        out.positions.push_back(ct_head.positions[orig * 3u + 1u]);
        out.positions.push_back(ct_head.positions[orig * 3u + 2u]);
        if (has_norm) {
          out.normals.push_back(ct_head.normals[orig * 3u + 0u]);
          out.normals.push_back(ct_head.normals[orig * 3u + 1u]);
          out.normals.push_back(ct_head.normals[orig * 3u + 2u]);
        }
        out.vertex_ao.push_back(has_ao ? head_ao[orig] : 228u);
      }
      out.indices.push_back(nid);
    }
  }
  if (out.normals.size() != out.positions.size()) recompute_mesh_normals(out, 228u);

  // Surface-preserving tangential fairing of open cranial suture boundary loops + 1-ring interior relaxation:
  // turns jagged triangle-grid sawtooth cuts into razor-smooth organic suture curves glued to the CT bone
  // while keeping 100% identical vertex/triangle counts (`morph=1`) across Female / Male / Ages 18-95!
  const size_t out_nv = out.positions.size() / 3u;
  if (out_nv > 64u && !out.indices.empty()) {
    auto ekey = [](uint32_t a, uint32_t b) -> uint64_t {
      const uint32_t lo = std::min(a, b), hi = std::max(a, b);
      return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
    };
    std::vector<uint64_t> b_edges;
    b_edges.reserve(out.indices.size());
    for (size_t t = 0u; t + 2u < out.indices.size(); t += 3u) {
      const uint32_t a = out.indices[t], b = out.indices[t + 1u], c = out.indices[t + 2u];
      b_edges.push_back(ekey(a, b));
      b_edges.push_back(ekey(b, c));
      b_edges.push_back(ekey(c, a));
    }
    std::sort(b_edges.begin(), b_edges.end());

    std::vector<std::array<uint32_t, 2>> b_pair(out_nv, {0u, 0u});
    std::vector<uint8_t> b_deg(out_nv, 0u);
    std::vector<uint8_t> is_bndry(out_nv, 0u);
    for (size_t i = 0u; i < b_edges.size(); ) {
      size_t j = i + 1u;
      while (j < b_edges.size() && b_edges[j] == b_edges[i]) ++j;
      if (j - i == 1u) {
        const uint64_t k = b_edges[i];
        const uint32_t u = static_cast<uint32_t>(k >> 32);
        const uint32_t v = static_cast<uint32_t>(k & 0xffffffffu);
        if (b_deg[u] < 2u) b_pair[u][b_deg[u]] = v;
        if (b_deg[u] < 255u) ++b_deg[u];
        if (b_deg[v] < 2u) b_pair[v][b_deg[v]] = u;
        if (b_deg[v] < 255u) ++b_deg[v];
        is_bndry[u] = 1u;
        is_bndry[v] = 1u;
      }
      i = j;
    }

    // 1-ring interior neighbors of boundary vertices (to prevent pinched slivers next to faired edges)
    std::vector<uint8_t> is_ring1(out_nv, 0u);
    std::vector<uint32_t> r1_off(out_nv + 1u, 0u);
    for (size_t t = 0u; t + 2u < out.indices.size(); t += 3u) {
      const uint32_t vs[3] = {out.indices[t], out.indices[t + 1u], out.indices[t + 2u]};
      if (!(is_bndry[vs[0]] || is_bndry[vs[1]] || is_bndry[vs[2]])) continue;
      for (int k = 0; k < 3; ++k) {
        if (!is_bndry[vs[k]]) {
          is_ring1[vs[k]] = 1u;
          r1_off[vs[k] + 1u] += 2u;
        }
      }
    }
    for (size_t v = 0u; v < out_nv; ++v) r1_off[v + 1u] += r1_off[v];
    std::vector<uint32_t> r1_adj(r1_off[out_nv]);
    std::vector<uint32_t> r1_cur = r1_off;
    for (size_t t = 0u; t + 2u < out.indices.size(); t += 3u) {
      const uint32_t vs[3] = {out.indices[t], out.indices[t + 1u], out.indices[t + 2u]};
      if (!(is_bndry[vs[0]] || is_bndry[vs[1]] || is_bndry[vs[2]])) continue;
      for (int k = 0; k < 3; ++k) {
        if (!is_bndry[vs[k]]) {
          r1_adj[r1_cur[vs[k]]++] = vs[(k + 1) % 3];
          r1_adj[r1_cur[vs[k]]++] = vs[(k + 2) % 3];
        }
      }
    }

    std::vector<float> tmp_pos(out.positions.size());
    // 10 iterations of parallel tangential boundary curve smoothing + gentle 1-ring equilibration (1T == 8T bit-exact).
    for (int it = 0; it < 10; ++it) {
      const bool relax_ring1 = (it % 2 == 1);
      bs::parallel_for_range(0u, out_nv, [&](size_t vb, size_t ve) {
        for (size_t v = vb; v < ve; ++v) {
          if (is_bndry[v] && b_deg[v] == 2u) {
            const uint32_t p = b_pair[v][0], q = b_pair[v][1];
            const Vec3 pv{out.positions[v * 3u], out.positions[v * 3u + 1u], out.positions[v * 3u + 2u]};
            const Vec3 mid{
                0.5f * (out.positions[p * 3u] + out.positions[q * 3u]),
                0.5f * (out.positions[p * 3u + 1u] + out.positions[q * 3u + 1u]),
                0.5f * (out.positions[p * 3u + 2u] + out.positions[q * 3u + 2u]),
            };
            const Vec3 n{out.normals[v * 3u], out.normals[v * 3u + 1u], out.normals[v * 3u + 2u]};
            Vec3 d = mid - pv;
            // Project out surface-normal component so boundary stays strictly on the CT cortical surface!
            const float dn = d.x * n.x + d.y * n.y + d.z * n.z;
            d = d - n * dn;
            tmp_pos[v * 3u + 0u] = pv.x + d.x * 0.48f;
            tmp_pos[v * 3u + 1u] = pv.y + d.y * 0.48f;
            tmp_pos[v * 3u + 2u] = pv.z + d.z * 0.48f;
          } else if (relax_ring1 && is_ring1[v] && r1_off[v] < r1_off[v + 1u]) {
            Vec3 avg{};
            const uint32_t rb = r1_off[v], re = r1_off[v + 1u];
            for (uint32_t k = rb; k < re; ++k) {
              const uint32_t nb = r1_adj[k];
              avg.x += out.positions[nb * 3u + 0u];
              avg.y += out.positions[nb * 3u + 1u];
              avg.z += out.positions[nb * 3u + 2u];
            }
            const float inv_n = 1.0f / static_cast<float>(re - rb);
            avg = avg * inv_n;
            const Vec3 pv{out.positions[v * 3u], out.positions[v * 3u + 1u], out.positions[v * 3u + 2u]};
            const Vec3 n{out.normals[v * 3u], out.normals[v * 3u + 1u], out.normals[v * 3u + 2u]};
            Vec3 d = avg - pv;
            const float dn = d.x * n.x + d.y * n.y + d.z * n.z;
            d = d - n * dn;
            tmp_pos[v * 3u + 0u] = pv.x + d.x * 0.24f;
            tmp_pos[v * 3u + 1u] = pv.y + d.y * 0.24f;
            tmp_pos[v * 3u + 2u] = pv.z + d.z * 0.24f;
          } else {
            tmp_pos[v * 3u + 0u] = out.positions[v * 3u + 0u];
            tmp_pos[v * 3u + 1u] = out.positions[v * 3u + 1u];
            tmp_pos[v * 3u + 2u] = out.positions[v * 3u + 2u];
          }
        }
      }, 512u);
      out.positions.swap(tmp_pos);
    }
    recompute_mesh_normals(out, 228u);
  }
  return out;
}

ProceduralBoneMesh extract_ct_head_subset(
    const ProceduralBoneMesh& ct_head, const HeadFrame& hf, const BodyGenome& genome,
    CranialBoneId want_id, const char* name, const char* fma_id,
    const ProceduralBoneMesh* mask_ref = nullptr) {
  const size_t nv = ct_head.positions.size() / 3u;
  if (nv == 0u) {
    ProceduralBoneMesh empty;
    empty.fma_id = fma_id;
    empty.name = name;
    empty.material = BoneMaterialKind::CorticalBone;
    empty.hounsfield_units = ct_head.hounsfield_units;
    empty.represented_bone_count = 1u;
    return empty;
  }
  const ProceduralBoneMesh& ref_m =
      (mask_ref && mask_ref->positions.size() == ct_head.positions.size()) ? *mask_ref : ct_head;
  const bool same_ref = (&ref_m == &ct_head);
  std::vector<uint8_t> head_ao;
  std::vector<CranialBoneId> vcls;
  compute_suture_ao_and_classify(ct_head, hf, genome, head_ao, same_ref ? &vcls : nullptr);
  if (!same_ref) {
    const HeadFrame ref_hf = compute_head_frame(ref_m);
    vcls = classify_all_head_vertices(ref_m, ref_hf);
  }
  return extract_ct_head_subset_classified(ct_head, head_ao, vcls, want_id, name, fma_id, nullptr);
}

}  // namespace

void apply_cranial_suture_ao(ProceduralBoneMesh& ct_head, const BodyGenome& genome) noexcept {
  const size_t nv = ct_head.positions.size() / 3u;
  if (nv == 0u) return;
  if (ct_head.vertex_ao.size() != nv) ct_head.vertex_ao.assign(nv, 228u);
  const auto hf = compute_head_frame(ct_head);

  // Cranial sutures are sharp and clearly grooved in young adults (18-35) and progressively
  // obliterate / synostose with adult aging (55-95)!
  const float suture_vis = static_cast<float>(1.0 - 0.72 * std::clamp((genome.age_years - 25.0) / 62.0, 0.0, 1.0));
  if (suture_vis <= 0.05f) return;

  // Keep vertex AO patina ultra-subtle on the unified Head mesh so the sub-pixel fractal
  // suture shader renders razor-sharp 0.4-0.7 mm interdigitating grooves with ZERO blurry halo!
  bs::parallel_for_range(0u, nv, [&](size_t vb, size_t ve) {
    for (size_t i = vb; i < ve; ++i) {
      const float ux = (ct_head.positions[i * 3u + 0u] - hf.ctr.x) / hf.half.x;
      const float uy = (ct_head.positions[i * 3u + 1u] - hf.ctr.y) / hf.half.y;
      const float uz = (ct_head.positions[i * 3u + 2u] - hf.ctr.z) / hf.half.z;
      const float d = classify_head_vertex(ux, uy, uz).second;
      if (d < 0.011f) {
        const float g = (1.0f - d / 0.011f);
        const float darken = 1.0f - 0.07f * suture_vis * g * g;
        ct_head.vertex_ao[i] = static_cast<uint8_t>(
            std::clamp(static_cast<float>(ct_head.vertex_ao[i]) * darken, 72.0f, 255.0f));
      }
    }
  }, 1024u);
}

std::vector<ProceduralBoneMesh> decompose_ct_head_into_21_bones(
    const ProceduralBoneMesh& ct_head, const BodyGenome& genome) {
  const auto hf = compute_head_frame(ct_head);

  // 12 surface-dominant CT skull bones extracted directly from the 192,145-tri real clinical CT Head!
  struct CtSubSpec {
    CranialBoneId id;
    const char* name;
    const char* fma;
  };
  static constexpr CtSubSpec kCtSubs[12] = {
      {CranialBoneId::Frontal,    "FrontalBone",  "FMA:52734"},
      {CranialBoneId::ParietalL,  "Parietal_L",   "FMA:9613"},
      {CranialBoneId::ParietalR,  "Parietal_R",   "FMA:9613"},
      {CranialBoneId::TemporalL,  "Temporal_L",   "FMA:52737"},
      {CranialBoneId::TemporalR,  "Temporal_R",   "FMA:52737"},
      {CranialBoneId::Occipital,  "OccipitalBone","FMA:52735"},
      {CranialBoneId::MaxillaL,   "Maxilla_L",    "FMA:9711"},
      {CranialBoneId::MaxillaR,   "Maxilla_R",    "FMA:9711"},
      {CranialBoneId::ZygomaticL, "Zygomatic_L",  "FMA:52747"},
      {CranialBoneId::ZygomaticR, "Zygomatic_R",  "FMA:52747"},
      {CranialBoneId::NasalL,     "Nasal_L",      "FMA:52743"},
      {CranialBoneId::NasalR,     "Nasal_R",      "FMA:52743"},
  };

  // Fused single-pass parallel vertex classification + suture AO + deterministic chunked triangle bucketing.
  std::vector<uint8_t> head_ao;
  std::vector<CranialBoneId> vcls;
  compute_suture_ao_and_classify(ct_head, hf, genome, head_ao, &vcls);
  const size_t nv = ct_head.positions.size() / 3u;
  const size_t nt = ct_head.indices.size() / 3u;

  std::array<int, 22> id_to_slot{};
  id_to_slot.fill(-1);
  for (int s = 0; s < 12; ++s) {
    id_to_slot[static_cast<size_t>(kCtSubs[s].id)] = s;
  }

  std::array<std::vector<size_t>, 12> bucket_tris;
  if (nv > 0u && nt > 0u) {
    const size_t n_chunks = std::max<size_t>(1u, std::min<size_t>(32u, (nt + 4095u) / 4096u));
    const size_t chunk_sz = (nt + n_chunks - 1u) / n_chunks;
    std::vector<std::array<std::vector<size_t>, 12>> chunk_buckets(n_chunks);
    bs::parallel_for(0u, n_chunks, [&](size_t ci) {
      const size_t tb = ci * chunk_sz;
      const size_t te = std::min(nt, tb + chunk_sz);
      auto& cb = chunk_buckets[ci];
      for (size_t t = tb; t < te; ++t) {
        const size_t idx0 = t * 3u;
        const uint32_t i0 = ct_head.indices[idx0 + 0u];
        const uint32_t i1 = ct_head.indices[idx0 + 1u];
        const uint32_t i2 = ct_head.indices[idx0 + 2u];
        if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
        const CranialBoneId c0 = vcls[i0], c1 = vcls[i1], c2 = vcls[i2];
        CranialBoneId maj = static_cast<CranialBoneId>(0u);
        if (c0 == c1 || c0 == c2) maj = c0;
        else if (c1 == c2) maj = c1;
        else continue;
        const int slot = id_to_slot[static_cast<size_t>(maj)];
        if (slot >= 0) cb[static_cast<size_t>(slot)].push_back(idx0);
      }
    }, 1u);

    for (size_t s = 0u; s < 12u; ++s) {
      size_t total_s = 0u;
      for (size_t ci = 0u; ci < n_chunks; ++ci) total_s += chunk_buckets[ci][s].size();
      bucket_tris[s].reserve(total_s);
      for (size_t ci = 0u; ci < n_chunks; ++ci) {
        const auto& src = chunk_buckets[ci][s];
        bucket_tris[s].insert(bucket_tris[s].end(), src.begin(), src.end());
      }
    }
  }

  // Parallel extraction of all 21 cranial & facial bones with fixed deterministic output ordering (1T == 8T bit-exact).
  std::vector<ProceduralBoneMesh> out(21u);
  bs::parallel_for(0u, 21u, [&](size_t idx) {
    if (idx < 12u) {
      const auto& s = kCtSubs[idx];
      out[idx] = extract_ct_head_subset_classified(ct_head, head_ao, vcls, s.id, s.name, s.fma, &bucket_tris[idx]);
      return;
    }
    switch (idx) {
      case 12u: out[idx] = build_anatomical_sphenoid(hf); break;
      case 13u: out[idx] = build_anatomical_ethmoid(hf); break;
      case 14u: out[idx] = build_anatomical_vomer(hf); break;
      case 15u: out[idx] = build_anatomical_palatine(hf, true); break;
      case 16u: out[idx] = build_anatomical_palatine(hf, false); break;
      case 17u: out[idx] = build_anatomical_lacrimal(hf, true); break;
      case 18u: out[idx] = build_anatomical_lacrimal(hf, false); break;
      case 19u: out[idx] = build_anatomical_inferior_concha(hf, true); break;
      case 20u: out[idx] = build_anatomical_inferior_concha(hf, false); break;
      default: break;
    }
  }, 1u);

  return out;
}

ProceduralBoneMesh extract_isolated_cranial_bone(
    const ProceduralBoneMesh& ct_head, BoneIsolationTarget target, const BodyGenome& genome,
    const ProceduralBoneMesh* mask_ref_head) {
  const auto hf = compute_head_frame(ct_head);

  switch (target) {
    case BoneIsolationTarget::SphenoidBone:
      return build_anatomical_sphenoid(hf);
    case BoneIsolationTarget::EthmoidBone:
      return build_anatomical_ethmoid(hf);
    case BoneIsolationTarget::VomerBone:
      return build_anatomical_vomer(hf);
    case BoneIsolationTarget::PalatineRight:
      return build_anatomical_palatine(hf, false);
    case BoneIsolationTarget::LacrimalRight:
      return build_anatomical_lacrimal(hf, false);
    case BoneIsolationTarget::InferiorNasalConchaRight:
      return build_anatomical_inferior_concha(hf, false);
    case BoneIsolationTarget::FrontalBone:
      return extract_ct_head_subset(ct_head, hf, genome, CranialBoneId::Frontal, "FrontalBone", "FMA:52734", mask_ref_head);
    case BoneIsolationTarget::ParietalRight:
      return extract_ct_head_subset(ct_head, hf, genome, CranialBoneId::ParietalR, "Parietal_R", "FMA:9613", mask_ref_head);
    case BoneIsolationTarget::TemporalRight:
      return extract_ct_head_subset(ct_head, hf, genome, CranialBoneId::TemporalR, "Temporal_R", "FMA:52737", mask_ref_head);
    case BoneIsolationTarget::OccipitalBone:
      return extract_ct_head_subset(ct_head, hf, genome, CranialBoneId::Occipital, "OccipitalBone", "FMA:52735", mask_ref_head);
    case BoneIsolationTarget::MaxillaRight:
      return extract_ct_head_subset(ct_head, hf, genome, CranialBoneId::MaxillaR, "Maxilla_R", "FMA:9711", mask_ref_head);
    case BoneIsolationTarget::ZygomaticRight:
      return extract_ct_head_subset(ct_head, hf, genome, CranialBoneId::ZygomaticR, "Zygomatic_R", "FMA:52747", mask_ref_head);
    case BoneIsolationTarget::NasalBones: {
      const ProceduralBoneMesh& ref_m =
          (mask_ref_head && mask_ref_head->positions.size() == ct_head.positions.size())
              ? *mask_ref_head
              : ct_head;
      const bool same_ref = (&ref_m == &ct_head);
      std::vector<uint8_t> head_ao;
      std::vector<CranialBoneId> vcls;
      compute_suture_ao_and_classify(ct_head, hf, genome, head_ao, same_ref ? &vcls : nullptr);
      if (!same_ref) {
        const HeadFrame ref_hf = compute_head_frame(ref_m);
        vcls = classify_all_head_vertices(ref_m, ref_hf);
      }
      std::array<ProceduralBoneMesh, 2> nasals;
      bs::parallel_for(0u, 2u, [&](size_t s) {
        if (s == 0u) {
          nasals[0] = extract_ct_head_subset_classified(
              ct_head, head_ao, vcls, CranialBoneId::NasalL, "NasalBones", "FMA:52743");
        } else {
          nasals[1] = extract_ct_head_subset_classified(
              ct_head, head_ao, vcls, CranialBoneId::NasalR, "Nasal_R", "FMA:52743");
        }
      }, 1u);
      auto& nl = nasals[0];
      const auto& nr = nasals[1];
      const uint32_t vb = static_cast<uint32_t>(nl.positions.size() / 3u);
      nl.positions.insert(nl.positions.end(), nr.positions.begin(), nr.positions.end());
      nl.normals.insert(nl.normals.end(), nr.normals.begin(), nr.normals.end());
      nl.vertex_ao.insert(nl.vertex_ao.end(), nr.vertex_ao.begin(), nr.vertex_ao.end());
      for (uint32_t idx : nr.indices) nl.indices.push_back(vb + idx);
      nl.represented_bone_count = 2u;
      return nl;
    }
    default: {
      ProceduralBoneMesh head_suture = ct_head;
      apply_cranial_suture_ao(head_suture, genome);
      return head_suture;
    }
  }
}

}  // namespace bs::anatomy
