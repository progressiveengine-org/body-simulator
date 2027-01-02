// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Live Post-Pose Gravity-Driven Geriatric Pendulous Breast, Seated Lap-Contact, Batwing &
 * FULL-Edition Perineal Involution Physics (`bs_core`, C++26).
 *
 * Infers the live posed thoracic frame `{r_chest, u_chest, n_chest}`, bilateral upper-arm axes /
 * overhead elevation, and flexed seated thigh/lap support surface directly from the posed meshes
 * (zero pose-name dependencies) and drives continuous C2 world-gravity `{0, -1, 0}` equilibrium
 * synchronously across `Skin_IntegumentTorso`, `Adipose_TorsoSubcutaneous`, `Adipose_MammaryCooper`,
 * `Skin_IntegumentLimbs`, and `Adipose_LimbsGluteal` while preserving `morph=1, rig=1` topology.
 */
#include "anatomy/geriatric_ptosis_physics.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "anatomy/clean_slate_3d_body.h"
#include "anatomy/geriatric_ptosis_fairing.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {
namespace {

struct V3 { float x = 0.0f, y = 0.0f, z = 0.0f; };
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
  return (l > 1e-8f) ? (a * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f};
}
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float sqf(float v) noexcept { return v * v; }
inline bool is_finite_v3(const V3& v) noexcept { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}
inline float quintic_falloff01(float u) noexcept {
  const float t = clamp01(u);
  return 1.0f - t * t * t * (10.0f - 15.0f * t + 6.0f * t * t);
}
inline uint64_t edge_key(uint32_t a, uint32_t b) noexcept {
  return (static_cast<uint64_t>(std::min(a, b)) << 32u) | static_cast<uint64_t>(std::max(a, b));
}
inline int64_t seam_quant_key(const V3& p) noexcept {
  const int64_t ix = static_cast<int64_t>(std::llround(p.x * 4000.0f)) + 100000;
  const int64_t iy = static_cast<int64_t>(std::llround(p.y * 4000.0f)) + 100000;
  const int64_t iz = static_cast<int64_t>(std::llround(p.z * 4000.0f)) + 100000;
  return ((ix & 0x1FFFFFLL) << 42) | ((iy & 0x1FFFFFLL) << 21) | (iz & 0x1FFFFFLL);
}
inline V3 read_pos(const ProceduralBoneMesh& m, size_t i) noexcept { return {m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]}; }
inline void write_pos(ProceduralBoneMesh& m, size_t i, const V3& p) noexcept { m.positions[i * 3u] = p.x; m.positions[i * 3u + 1u] = p.y; m.positions[i * 3u + 2u] = p.z; }
inline V3 read_nrm(const ProceduralBoneMesh& m, size_t i) noexcept {
  return (m.normals.size() == m.positions.size()) ? norm3({m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]}) : V3{0.0f, 0.0f, 1.0f};
}
inline void darken_ao(ProceduralBoneMesh& m, size_t i, float drop, int floor_ao) noexcept {
  if (i >= m.vertex_ao.size() || drop <= 0.5f) return;
  m.vertex_ao[i] = static_cast<uint8_t>(std::clamp(static_cast<int>(m.vertex_ao[i]) - static_cast<int>(std::lround(drop)), floor_ao, 255));
}

void recompute_part_normals(ProceduralBoneMesh& m) {
  const size_t nv = m.positions.size() / 3u;
  if (nv < 3u || m.indices.size() < 3u) return;
  std::vector<V3> acc(nv, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t + 2u < m.indices.size(); t += 3u) {
    const uint32_t ia = m.indices[t], ib = m.indices[t + 1u], ic = m.indices[t + 2u];
    if (ia >= nv || ib >= nv || ic >= nv) continue;
    const V3 fn = cross3(read_pos(m, ib) - read_pos(m, ia), read_pos(m, ic) - read_pos(m, ia));
    acc[ia] = acc[ia] + fn; acc[ib] = acc[ib] + fn; acc[ic] = acc[ic] + fn;
  }
  m.normals.resize(nv * 3u);
  for (size_t i = 0u; i < nv; ++i) { const V3 u = norm3(acc[i]); m.normals[i * 3u] = u.x; m.normals[i * 3u + 1u] = u.y; m.normals[i * 3u + 2u] = u.z; }
}

void build_adj_and_seam_safe(const ProceduralBoneMesh& m, std::vector<std::vector<uint32_t>>& adj, std::vector<float>& seam_safe) {
  const size_t nv = m.positions.size() / 3u;
  adj.assign(nv, std::vector<uint32_t>{}); seam_safe.assign(nv, 1.0f);
  if (nv < 3u || m.indices.size() < 3u) return;
  std::unordered_map<uint64_t, int> ecnt;
  ecnt.reserve(m.indices.size());
  for (size_t t = 0u; t + 2u < m.indices.size(); t += 3u) {
    const uint32_t a = m.indices[t], b = m.indices[t + 1u], c = m.indices[t + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    adj[a].push_back(b); adj[a].push_back(c); adj[b].push_back(a); adj[b].push_back(c); adj[c].push_back(a); adj[c].push_back(b);
    ++ecnt[edge_key(a, b)]; ++ecnt[edge_key(b, c)]; ++ecnt[edge_key(c, a)];
  }
  for (auto& nb : adj) { std::sort(nb.begin(), nb.end()); nb.erase(std::unique(nb.begin(), nb.end()), nb.end()); }
  std::vector<uint8_t> ring(nv, 255u);
  for (const auto& kv : ecnt) {
    if (kv.second == 1) { ring[static_cast<uint32_t>(kv.first >> 32u)] = 0u; ring[static_cast<uint32_t>(kv.first & 0xFFFFFFFFu)] = 0u; }
  }
  for (uint8_t r = 0u; r < 3u; ++r) {
    std::vector<uint8_t> nxt = ring;
    for (size_t i = 0u; i < nv; ++i) {
      if (ring[i] != 255u) continue;
      for (uint32_t nb : adj[i]) if (ring[nb] == r) { nxt[i] = static_cast<uint8_t>(r + 1u); break; }
    }
    ring.swap(nxt);
  }
  constexpr std::array<float, 4u> kRingW{0.0f, 0.25f, 0.65f, 0.92f};
  for (size_t i = 0u; i < nv; ++i) seam_safe[i] = (ring[i] < 4u) ? kRingW[ring[i]] : 1.0f;
}

void taubin_fair_masked(
    ProceduralBoneMesh& m, const std::vector<std::vector<uint32_t>>& adj,
    const std::vector<float>& fair_w, const std::vector<float>& seam_safe, int passes, float lam, float mu) {
  const size_t nv = m.positions.size() / 3u;
  if (nv < 4u || adj.size() != nv || fair_w.size() != nv || seam_safe.size() != nv) return;
  std::vector<V3> cur(nv);
  for (size_t i = 0u; i < nv; ++i) cur[i] = read_pos(m, i);
  std::vector<V3> nxt = cur;
  for (int p = 0; p < passes; ++p) {
    for (float step_k : {lam, mu}) {
      for (size_t i = 0u; i < nv; ++i) {
        const float w = fair_w[i] * seam_safe[i];
        if (w < 0.01f || adj[i].empty()) { nxt[i] = cur[i]; continue; }
        V3 avg{};
        for (uint32_t nb : adj[i]) avg = avg + cur[nb];
        avg = avg * (1.0f / static_cast<float>(adj[i].size()));
        const V3 cand = cur[i] + (avg - cur[i]) * (step_k * w);
        nxt[i] = is_finite_v3(cand) ? cand : cur[i];
      }
      cur.swap(nxt);
    }
  }
  for (size_t i = 0u; i < nv; ++i) write_pos(m, i, cur[i]);
}

struct PosedChestFrame {
  V3 origin{0.0f, 1.312f, 0.0f};
  V3 r_chest{1.0f, 0.0f, 0.0f};  // +X anatomical Left (viewer-right)
  V3 u_chest{0.0f, 1.0f, 0.0f};  // +Y cranial
  V3 n_chest{0.0f, 0.0f, 1.0f};  // +Z anterior
  float y_origin_n = 1.312f, h_sc = 1.0f;
  bool valid = false;

  V3 world_to_local_n(const V3& p) const noexcept {
    const V3 d = p - origin;
    const float inv_h = 1.0f / std::max(0.55f, h_sc);
    return {dot3(d, r_chest) * inv_h, y_origin_n + dot3(d, u_chest) * inv_h, dot3(d, n_chest) * inv_h};
  }
  V3 local_n_to_world(const V3& loc) const noexcept {
    return origin + r_chest * (loc.x * h_sc) + u_chest * ((loc.y - y_origin_n) * h_sc) + n_chest * (loc.z * h_sc);
  }
  V3 world_dir_to_local(const V3& dir) const noexcept {
    return {dot3(dir, r_chest), dot3(dir, u_chest), dot3(dir, n_chest)};
  }
};

struct ChestWallProfile {
  static constexpr size_t kBins = 28u;
  float y0 = 0.84f, y1 = 1.42f;
  std::array<float, kBins> z_mid{}, z_lat{};
  bool valid = false;

  float eval_z(float yn, float axn) const noexcept {
    const float f = std::clamp((yn - y0) / (y1 - y0) * static_cast<float>(kBins - 1u),
                               0.0f, static_cast<float>(kBins - 1u) - 1e-4f);
    const size_t i0 = static_cast<size_t>(std::floor(f)), i1 = std::min(i0 + 1u, kBins - 1u);
    const float t = f - static_cast<float>(i0), u = clamp01((axn - 0.015f) / (0.150f - 0.015f));
    return (z_mid[i0] * (1.0f - t) + z_mid[i1] * t) * (1.0f - u * u) +
           (z_lat[i0] * (1.0f - t) + z_lat[i1] * t) * (u * u);
  }
};

ChestWallProfile build_chest_wall_profile(const ProceduralBoneMesh& mesh, const PosedChestFrame& frame) {
  ChestWallProfile prof{};
  std::array<float, ChestWallProfile::kBins> mid_s{}, lat_s{};
  std::array<int, ChestWallProfile::kBins> mid_c{}, lat_c{};
  const size_t nv = mesh.positions.size() / 3u;
  const bool has_n = (mesh.normals.size() == nv * 3u);
  for (size_t i = 0u; i < nv; ++i) {
    const V3 p = read_pos(mesh, i);
    if (!is_finite_v3(p)) continue;
    const V3 loc = frame.world_to_local_n(p);
    if (loc.y < prof.y0 || loc.y > prof.y1 || loc.z < 0.005f) continue;
    if (has_n && frame.world_dir_to_local(read_nrm(mesh, i)).z < 0.12f) continue;
    const float ax = std::fabs(loc.x);
    const float fk = (loc.y - prof.y0) / (prof.y1 - prof.y0) * static_cast<float>(ChestWallProfile::kBins - 1u);
    const size_t b = static_cast<size_t>(std::clamp(static_cast<int>(std::lround(fk)),
                                                    0, static_cast<int>(ChestWallProfile::kBins - 1u)));
    if (ax < 0.028f) { mid_s[b] += loc.z; ++mid_c[b]; }
    else if (ax > 0.132f && ax < 0.168f) { lat_s[b] += loc.z; ++lat_c[b]; }
  }
  size_t ok_mid = 0u;
  for (size_t b = 0u; b < ChestWallProfile::kBins; ++b) {
    if (mid_c[b] > 0) { prof.z_mid[b] = mid_s[b] / static_cast<float>(mid_c[b]); ++ok_mid; }
    else prof.z_mid[b] = 0.082f;
    prof.z_lat[b] = (lat_c[b] > 0) ? (lat_s[b] / static_cast<float>(lat_c[b])) : (prof.z_mid[b] - 0.036f);
  }
  if (ok_mid < 3u) return prof;
  auto smooth_arr = [](std::array<float, ChestWallProfile::kBins>& a, const std::array<int, ChestWallProfile::kBins>& c) {
    for (size_t b = 0u; b < ChestWallProfile::kBins; ++b) {
      if (c[b] > 0) continue;
      size_t best = b, bd = ChestWallProfile::kBins + 1u;
      for (size_t j = 0u; j < ChestWallProfile::kBins; ++j) {
        if (c[j] <= 0) continue;
        const size_t d = (j > b) ? (j - b) : (b - j);
        if (d < bd) { bd = d; best = j; }
      }
      if (bd <= ChestWallProfile::kBins) a[b] = a[best];
    }
    for (int sm = 0; sm < 3; ++sm) {
      const auto prev = a;
      for (size_t b = 1u; b + 1u < ChestWallProfile::kBins; ++b)
        a[b] = 0.25f * prev[b - 1u] + 0.50f * prev[b] + 0.25f * prev[b + 1u];
    }
  };
  smooth_arr(prof.z_mid, mid_c);
  smooth_arr(prof.z_lat, lat_c);
  for (size_t b = 0u; b < ChestWallProfile::kBins; ++b) prof.z_lat[b] = std::min(prof.z_lat[b], prof.z_mid[b] - 0.015f);
  prof.valid = true;
  return prof;
}

const ProceduralBoneMesh* find_part_const(const ProceduralSkeleton& skel, const char* name) noexcept {
  for (const auto& pt : skel.parts) if (pt.name == name && !pt.positions.empty()) return &pt;
  return nullptr;
}

bool compute_part_centroid(const ProceduralBoneMesh& m, V3& out_ctr) noexcept {
  const size_t nv = m.positions.size() / 3u;
  double sx = 0.0, sy = 0.0, sz = 0.0; size_t cnt = 0u;
  for (size_t i = 0u; i < nv; ++i) {
    const V3 p = read_pos(m, i);
    if (!is_finite_v3(p)) continue;
    sx += p.x; sy += p.y; sz += p.z; ++cnt;
  }
  if (cnt == 0u) return false;
  const double inv = 1.0 / static_cast<double>(cnt);
  out_ctr = {static_cast<float>(sx * inv), static_cast<float>(sy * inv), static_cast<float>(sz * inv)};
  return true;
}

bool compute_joint_centroid(const ProceduralBoneMesh& m, uint8_t jid, V3& out) noexcept {
  const size_t n = m.positions.size() / 3u;
  if (m.vertex_joint_id.size() != n) return false;
  double sx = 0.0, sy = 0.0, sz = 0.0; size_t cnt = 0u;
  for (size_t i = 0u; i < n; ++i) {
    if (m.vertex_joint_id[i] != jid) continue;
    const V3 p = read_pos(m, i);
    if (!is_finite_v3(p)) continue;
    sx += p.x; sy += p.y; sz += p.z; ++cnt;
  }
  if (cnt < 4u) return false;
  const double inv = 1.0 / static_cast<double>(cnt);
  out = {static_cast<float>(sx * inv), static_cast<float>(sy * inv), static_cast<float>(sz * inv)};
  return true;
}

PosedChestFrame estimate_posed_chest_frame(const ProceduralSkeleton& skel, float h_sc) {
  PosedChestFrame fr{};
  fr.h_sc = std::clamp(h_sc, 0.72f, 1.32f);

  // Tier 1: Live skeletal thoracic cage landmarks (Sternum + T2..T4 + T9..T11 + Rib4..6 L/R)
  V3 c_stern{};
  if (const auto* ps = find_part_const(skel, "Sternum"); ps && compute_part_centroid(*ps, c_stern)) {
    auto avg3 = [&](const std::array<const char*, 3>& names, V3& out) -> bool {
      V3 s{}; int n = 0;
      for (const char* nm : names) {
        V3 c{};
        if (const auto* pt = find_part_const(skel, nm); pt && compute_part_centroid(*pt, c)) { s = s + c; ++n; }
      }
      if (n == 0) return false;
      out = s * (1.0f / static_cast<float>(n)); return true;
    };
    V3 sp_hi{}, sp_lo{}, rib_l{}, rib_r{};
    if (avg3({"T2", "T3", "T4"}, sp_hi) && avg3({"T9", "T10", "T11"}, sp_lo)) {
      const V3 u_raw = norm3(sp_hi - sp_lo), d_sn = c_stern - (sp_hi + sp_lo) * 0.5f, n_raw = d_sn - u_raw * dot3(d_sn, u_raw);
      if (len3(n_raw) > 1e-4f) {
        fr.u_chest = u_raw; fr.n_chest = norm3(n_raw); fr.r_chest = norm3(cross3(fr.u_chest, fr.n_chest));
        if (avg3({"Rib4_L", "Rib5_L", "Rib6_L"}, rib_l) && avg3({"Rib4_R", "Rib5_R", "Rib6_R"}, rib_r) &&
            dot3(fr.r_chest, rib_l - rib_r) < 0.0f) {
          fr.r_chest = fr.r_chest * -1.0f; fr.n_chest = norm3(cross3(fr.r_chest, fr.u_chest));
        }
        fr.y_origin_n = 1.312f; fr.origin = c_stern - fr.n_chest * (0.074f * fr.h_sc); fr.valid = true;
        return fr;
      }
    }
  }

  // Tier 2: Pure mesh-only fallback from Skin_IntegumentTorso / Adipose_TorsoSubcutaneous joint centroids
  const ProceduralBoneMesh* tor = find_part_const(skel, "Skin_IntegumentTorso");
  if (!tor) tor = find_part_const(skel, "Adipose_TorsoSubcutaneous");
  if (!tor) return fr;
  V3 c_th{}, c_lu{}, c_pe{}, c_cv{}, c_shl{}, c_shr{};
  const bool ok_th = compute_joint_centroid(*tor, static_cast<uint8_t>(RigJointId::Thorax), c_th);
  const bool ok_lu = compute_joint_centroid(*tor, static_cast<uint8_t>(RigJointId::Lumbar), c_lu);
  const bool ok_pe = compute_joint_centroid(*tor, static_cast<uint8_t>(RigJointId::PelvisRoot), c_pe);
  const bool ok_cv = compute_joint_centroid(*tor, static_cast<uint8_t>(RigJointId::Cervical), c_cv);
  bool ok_sh = compute_joint_centroid(*tor, static_cast<uint8_t>(RigJointId::ShoulderL), c_shl) &&
               compute_joint_centroid(*tor, static_cast<uint8_t>(RigJointId::ShoulderR), c_shr);
  if (!ok_sh) {
    const ProceduralBoneMesh* lmb = find_part_const(skel, "Skin_IntegumentLimbs");
    if (!lmb) lmb = find_part_const(skel, "Adipose_LimbsGluteal");
    if (lmb) {
      ok_sh = compute_joint_centroid(*lmb, static_cast<uint8_t>(RigJointId::UpperArmL), c_shl) &&
              compute_joint_centroid(*lmb, static_cast<uint8_t>(RigJointId::UpperArmR), c_shr);
    }
  }
  const V3 u_vec = (ok_cv && ok_lu) ? norm3(c_cv - c_lu) : ((ok_th && ok_pe) ? norm3(c_th - c_pe) : V3{0.0f, 1.0f, 0.0f});
  V3 r_vec{1.0f, 0.0f, 0.0f};
  if (ok_sh) {
    const V3 raw_r = (c_shl - c_shr) - u_vec * dot3(c_shl - c_shr, u_vec);
    if (len3(raw_r) > 1e-4f) r_vec = norm3(raw_r);
  }
  fr.u_chest = u_vec;
  fr.n_chest = norm3(cross3(r_vec, u_vec));
  fr.r_chest = norm3(cross3(fr.u_chest, fr.n_chest));
  fr.y_origin_n = ok_sh ? 1.372f : 1.245f;
  fr.origin = ok_sh ? ((c_shl + c_shr) * 0.5f) : (ok_th ? c_th : V3{0.0f, 1.245f * fr.h_sc, 0.0f});
  fr.valid = true;
  return fr;
}

struct LiveArmFrame {
  V3 p_sh{}, p_el{}, axis{0.0f, -1.0f, 0.0f};
  float length_m = 0.28f, elev_01 = 0.0f;
  bool valid = false;
};

std::array<LiveArmFrame, 2u> detect_live_arm_frames(
    const ProceduralSkeleton& skel,
    const PosedChestFrame& frame,
    const SoftTissuePoseDeformOptions& opt,
    float h_sc) {
  std::array<LiveArmFrame, 2u> arms{};
  const ProceduralBoneMesh* lmb = find_part_const(skel, "Skin_IntegumentLimbs");
  if (!lmb) lmb = find_part_const(skel, "Adipose_LimbsGluteal");
  for (int si = 0; si < 2; ++si) {
    const bool is_l = (si == 0);
    const float sgn = is_l ? 1.0f : -1.0f;
    LiveArmFrame& af = arms[static_cast<size_t>(si)];
    const V3 sh_ref = frame.local_n_to_world({sgn * 0.175f, 1.375f, -0.012f});
    if (const auto* hum = find_part_const(skel, is_l ? "Humerus_L" : "Humerus_R"); hum && hum->positions.size() >= 18u) {
      float dmin = 1e9f, dmax = -1.0f;
      V3 p_n = sh_ref, p_f = sh_ref;
      for (size_t i = 0u; i < hum->positions.size() / 3u; ++i) {
        const V3 p = read_pos(*hum, i);
        const float d = len3(p - sh_ref);
        if (d < dmin) { dmin = d; p_n = p; }
        if (d > dmax) { dmax = d; p_f = p; }
      }
      const float l = len3(p_f - p_n);
      if (l > 0.16f * h_sc && l < 0.45f * h_sc) {
        af.p_sh = p_n; af.p_el = p_f; af.axis = norm3(p_f - p_n); af.length_m = l; af.valid = true;
      }
    }
    if (!af.valid && lmb) {
      V3 c_ua{}, c_fa{};
      const uint8_t j_ua = static_cast<uint8_t>(is_l ? RigJointId::UpperArmL : RigJointId::UpperArmR);
      const uint8_t j_fa = static_cast<uint8_t>(is_l ? RigJointId::ForearmL : RigJointId::ForearmR);
      if (compute_joint_centroid(*lmb, j_ua, c_ua) && compute_joint_centroid(*lmb, j_fa, c_fa)) {
        const V3 ax = norm3(c_fa - c_ua);
        const float hl = 0.145f * h_sc;
        af.p_sh = c_ua - ax * hl; af.p_el = c_ua + ax * hl; af.axis = ax; af.length_m = 2.0f * hl; af.valid = true;
      }
    }
    const float opt_e = clamp01(((is_l ? opt.left_shoulder_elev_deg : opt.right_shoulder_elev_deg) - 20.0f) / 115.0f);
    const float live_e = af.valid ? smoothstep01(-0.12f, 0.78f, dot3(af.axis, frame.u_chest)) : 0.0f;
    af.elev_01 = std::max(live_e, opt_e);
  }
  return arms;
}

struct SeatedSupportGrid {
  static constexpr int kN = 28;
  V3 origin{}, h_right{1.0f, 0.0f, 0.0f}, h_fwd{0.0f, 0.0f, 1.0f};
  float half_span_m = 0.34f;
  std::array<float, static_cast<size_t>(kN * kN)> y_max{};
  bool has_support = false;

  float sample_y(const V3& pw) const noexcept {
    if (!has_support) return -1e9f;
    const V3 d = pw - origin;
    const float u = (dot3(d, h_right) + half_span_m) / (2.0f * half_span_m) * static_cast<float>(kN - 1);
    const float v = (dot3(d, h_fwd) + half_span_m) / (2.0f * half_span_m) * static_cast<float>(kN - 1);
    if (u < 0.0f || u > static_cast<float>(kN - 1) || v < 0.0f || v > static_cast<float>(kN - 1)) return -1e9f;
    const int iu = std::clamp(static_cast<int>(std::floor(u)), 0, kN - 2);
    const int iv = std::clamp(static_cast<int>(std::floor(v)), 0, kN - 2);
    const float fu = u - static_cast<float>(iu), fv = v - static_cast<float>(iv);
    const float y00 = y_max[static_cast<size_t>(iv * kN + iu)], y10 = y_max[static_cast<size_t>(iv * kN + iu + 1)];
    const float y01 = y_max[static_cast<size_t>((iv + 1) * kN + iu)], y11 = y_max[static_cast<size_t>((iv + 1) * kN + iu + 1)];
    const float ym = std::max(std::max(y00, y10), std::max(y01, y11));
    if (ym < -1e5f) return -1e9f;
    auto sf = [&](float val) noexcept { return (val > -1e5f) ? val : ym; };
    return (sf(y00) * (1.0f - fu) + sf(y10) * fu) * (1.0f - fv) + (sf(y01) * (1.0f - fu) + sf(y11) * fu) * fv;
  }
};

SeatedSupportGrid build_seated_support_grid(const ProceduralSkeleton& skel, const PosedChestFrame& frame, float h_sc) {
  SeatedSupportGrid sg{};
  sg.y_max.fill(-1e9f);
  sg.origin = frame.origin;
  sg.half_span_m = 0.36f * std::max(0.75f, h_sc);

  // Never trigger seated thigh support while supine (chest facing upward toward +Y)
  if (dot3(frame.n_chest, V3{0.0f, 1.0f, 0.0f}) > 0.55f) return sg;

  const V3 hr{frame.r_chest.x, 0.0f, frame.r_chest.z};
  sg.h_right = (len3(hr) > 1e-4f) ? norm3(hr) : V3{1.0f, 0.0f, 0.0f};
  V3 hf = cross3(V3{0.0f, 1.0f, 0.0f}, sg.h_right);
  if (dot3(hf, frame.n_chest) < 0.0f) hf = hf * -1.0f;
  sg.h_fwd = norm3(hf);

  const ProceduralBoneMesh* lmb = find_part_const(skel, "Skin_IntegumentLimbs");
  if (!lmb) lmb = find_part_const(skel, "Adipose_LimbsGluteal");
  const ProceduralBoneMesh* tor = find_part_const(skel, "Skin_IntegumentTorso");
  if (!tor) tor = find_part_const(skel, "Adipose_TorsoSubcutaneous");
  if (!lmb || lmb->vertex_joint_id.size() != lmb->positions.size() / 3u) return sg;

  // Verify thighs are genuinely flexed forward toward horizontal (seated lap) rather than vertical standing:
  // Measure Pelvis -> Thigh (handles 90-deg bent seated knees where LowerLeg hangs straight down!) AND
  // Thigh -> LowerLeg (handles straight-leg long-sitting).
  V3 c_pel{};
  const bool has_pel = (tor && compute_joint_centroid(*tor, static_cast<uint8_t>(RigJointId::PelvisRoot), c_pel)) ||
                       compute_joint_centroid(*lmb, static_cast<uint8_t>(RigJointId::PelvisRoot), c_pel);
  bool thighs_seated = false;
  for (int si = 0; si < 2; ++si) {
    V3 c_th{}, c_lg{};
    const uint8_t j_t = static_cast<uint8_t>(si == 0 ? RigJointId::ThighL : RigJointId::ThighR);
    const uint8_t j_l = static_cast<uint8_t>(si == 0 ? RigJointId::LowerLegL : RigJointId::LowerLegR);
    const bool ok_th = compute_joint_centroid(*lmb, j_t, c_th);
    const bool ok_lg = compute_joint_centroid(*lmb, j_l, c_lg);
    if (ok_th && has_pel) {
      const V3 th_dir = norm3(c_th - c_pel);
      if (dot3(th_dir, sg.h_fwd) > 0.42f && (-th_dir.y) < 0.68f) {
        thighs_seated = true;
      }
    }
    if (ok_th && ok_lg && dot3(norm3(c_lg - c_th), sg.h_fwd) > 0.42f) {
      thighs_seated = true;
    }
  }
  if (!thighs_seated) return sg;

  auto splat = [&](const V3& pw) {
    const V3 d = pw - sg.origin;
    const float u = (dot3(d, sg.h_right) + sg.half_span_m) / (2.0f * sg.half_span_m) * static_cast<float>(SeatedSupportGrid::kN - 1);
    const float v = (dot3(d, sg.h_fwd) + sg.half_span_m) / (2.0f * sg.half_span_m) * static_cast<float>(SeatedSupportGrid::kN - 1);
    if (u < 0.0f || u >= static_cast<float>(SeatedSupportGrid::kN) || v < 0.0f || v >= static_cast<float>(SeatedSupportGrid::kN)) return;
    const size_t bi = static_cast<size_t>(std::clamp(static_cast<int>(std::lround(v)), 0, SeatedSupportGrid::kN - 1) * SeatedSupportGrid::kN +
                                          std::clamp(static_cast<int>(std::lround(u)), 0, SeatedSupportGrid::kN - 1));
    sg.y_max[bi] = std::max(sg.y_max[bi], pw.y);
    sg.has_support = true;
  };

  // Capture FULL proximal-to-distal seated thigh surface (including proximal PelvisRoot-blended thigh skin
  // directly beneath the pendulous breasts at z ~ +0.04..+0.48 m!), strictly below hip/lap level so the
  // vertical abdominal/lumbar wall NEVER enters the horizontal lap floor.
  const uint8_t j_tl = static_cast<uint8_t>(RigJointId::ThighL);
  const uint8_t j_tr = static_cast<uint8_t>(RigJointId::ThighR);
  const uint8_t j_pe = static_cast<uint8_t>(RigJointId::PelvisRoot);
  const size_t nvl = lmb->positions.size() / 3u;
  const bool has_jb_l = (lmb->vertex_joint_id_b.size() == nvl);
  float thigh_ref_ymax = -1e9f;
  for (size_t i = 0u; i < nvl; ++i) {
    const uint8_t ja = lmb->vertex_joint_id[i];
    if (ja != j_tl && ja != j_tr) continue;
    const V3 p = read_pos(*lmb, i);
    if (is_finite_v3(p)) thigh_ref_ymax = std::max(thigh_ref_ymax, p.y);
  }
  const float y_lap_cap = (thigh_ref_ymax > -1e5f) ? (thigh_ref_ymax + 0.048f * h_sc) : (frame.origin.y - 0.14f * h_sc);
  for (size_t i = 0u; i < nvl; ++i) {
    const uint8_t ja = lmb->vertex_joint_id[i];
    const uint8_t jb = has_jb_l ? lmb->vertex_joint_id_b[i] : ja;
    const bool is_thigh_v = (ja == j_tl || ja == j_tr || jb == j_tl || jb == j_tr || ja == j_pe);
    if (!is_thigh_v) continue;
    const V3 p = read_pos(*lmb, i);
    if (!is_finite_v3(p) || p.y > y_lap_cap) continue;
    const V3 loc = frame.world_to_local_n(p);
    if (loc.z > 0.018f && loc.y > 0.45f && loc.y < 1.18f && std::fabs(loc.x) < 0.28f) splat(p);
  }
  if (sg.has_support && tor && tor->vertex_joint_id.size() == tor->positions.size() / 3u) {
    // Only pelvic inguinal lap fold (strictly <= thigh top height, NEVER the vertical lumbar/abdominal wall!)
    for (size_t i = 0u; i < tor->positions.size() / 3u; ++i) {
      if (tor->vertex_joint_id[i] != j_pe) continue;
      const V3 p = read_pos(*tor, i);
      if (!is_finite_v3(p) || p.y > y_lap_cap) continue;
      const V3 loc = frame.world_to_local_n(p);
      if (loc.z > 0.028f && loc.y > 0.70f && loc.y < 0.94f && std::fabs(loc.x) < 0.18f) splat(p);
    }
    // Two gentle hole-fill passes + two C1 smoothing passes so the thigh/lap contact floor has zero cliff steps
    for (int pass = 0; pass < 2; ++pass) {
      const auto prev = sg.y_max;
      for (int iv = 1; iv + 1 < SeatedSupportGrid::kN; ++iv) {
        for (int iu = 1; iu + 1 < SeatedSupportGrid::kN; ++iu) {
          const size_t bi = static_cast<size_t>(iv * SeatedSupportGrid::kN + iu);
          if (prev[bi] > -1e5f) continue;
          float mx = -1e9f;
          for (int dv = -1; dv <= 1; ++dv)
            for (int du = -1; du <= 1; ++du)
              mx = std::max(mx, prev[static_cast<size_t>((iv + dv) * SeatedSupportGrid::kN + (iu + du))]);
          if (mx > -1e5f) sg.y_max[bi] = mx - 0.002f * h_sc;
        }
      }
    }
    for (int sm = 0; sm < 2; ++sm) {
      const auto prev = sg.y_max;
      for (int iv = 1; iv + 1 < SeatedSupportGrid::kN; ++iv) {
        for (int iu = 1; iu + 1 < SeatedSupportGrid::kN; ++iu) {
          const size_t bi = static_cast<size_t>(iv * SeatedSupportGrid::kN + iu);
          if (prev[bi] < -1e5f) continue;
          float sum = prev[bi] * 2.0f, wsum = 2.0f;
          for (int dv = -1; dv <= 1; ++dv) {
            for (int du = -1; du <= 1; ++du) {
              if (du == 0 && dv == 0) continue;
              const float nb = prev[static_cast<size_t>((iv + dv) * SeatedSupportGrid::kN + (iu + du))];
              if (nb > -1e5f) { sum += nb; wsum += 1.0f; }
            }
          }
          sg.y_max[bi] = sum / wsum;
        }
      }
    }
  }
  return sg;
}

}  // namespace

float eval_geriatric_ptosis_factor(const BodyGenome& genome) noexcept {
  const float age = static_cast<float>(std::clamp(genome.age_years, 18.0, 95.0));
  if (age <= 25.0f) return 0.0f;
  const float t_mid = smoothstep01(25.0f, 58.0f, age);
  const float t_sen = smoothstep01(54.0f, 90.0f, age);
  float pt = 0.18f * t_mid + 0.82f * t_sen;
  const float ecm_lax = clamp01(1.0f - static_cast<float>(genome.ecm.elastin_factor));
  pt = clamp01(pt + 0.22f * ecm_lax * smoothstep01(25.0f, 45.0f, age));
  const float bias = std::clamp(static_cast<float>(genome.phenotype.breast_ptosis_bias), -0.50f, 1.50f);
  return clamp01(pt * (1.0f + 0.20f * bias));
}

#if (defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)) || defined(BS_FULL_EDITION)
size_t apply_geriatric_perineal_involution(
    ProceduralBoneMesh& torso_sat, ProceduralBoneMesh* deep_fascia,
    ProceduralBoneMesh* perineal_sat, const BodyGenome& genome, float h_scale) {
  const float ptosis_01 = eval_geriatric_ptosis_factor(genome);
  if (ptosis_01 <= 1e-4f || genome.sex == BiologicalSex::Male) return 0u;
  const float ger_p = smoothstep01(0.32f, 1.00f, ptosis_01);
  const size_t nv = torso_sat.positions.size() / 3u;
  if (ger_p <= 1e-3f || nv < 64u) return 0u;

  const float hs = std::clamp(h_scale, 0.72f, 1.32f), inv_hs = 1.0f / hs;
  const float sen90_p = smoothstep01(54.0f, 90.0f, static_cast<float>(genome.age_years));
  const float flat_amp = (has_clean_3d_body_target(genome.preset_id) ? 0.0112f : 0.0046f) + 0.0034f * sen90_p;
  std::vector<std::vector<uint32_t>> adj;
  std::vector<float> seam_safe, fair_w(nv, 0.0f);
  build_adj_and_seam_safe(torso_sat, adj, seam_safe);

  size_t verts_mod = 0u; float z_sum = 0.0f; int c_cnt = 0;
  for (size_t i = 0u; i < nv; ++i) {
    const float ws = seam_safe[i];
    if (ws < 1e-4f) continue;
    V3 p = read_pos(torso_sat, i);
    const float yn = p.y * inv_hs, axn = std::fabs(p.x) * inv_hs, zn = p.z * inv_hs;
    if (yn < 0.775f || yn > 0.965f || axn > 0.115f || zn < 0.005f) continue;
    const float aw = smoothstep01(0.008f, 0.045f, zn) * smoothstep01(0.05f, 0.45f, read_nrm(torso_sat, i).z) * ws;
    const float mw = std::exp(-sqf((yn - 0.858f) / 0.042f)) * std::exp(-sqf(axn / 0.048f)) * aw;
    const float y_ing = 0.822f + 0.68f * std::max(0.0f, axn - 0.022f);
    const float iw = std::exp(-sqf((yn - y_ing) / 0.014f)) * smoothstep01(0.024f, 0.046f, axn) * (1.0f - smoothstep01(0.088f, 0.112f, axn)) * aw;
    const float sw = std::exp(-sqf((yn - 0.912f) / 0.015f)) * (1.0f - smoothstep01(0.055f, 0.095f, axn)) * aw;
    const float dz = (-flat_amp * mw + (-0.0028f + std::sin((yn - y_ing) * 260.0f) * 0.0014f) * iw - 0.0022f * sw) * ger_p;
    const float dy = -0.0038f * (mw + 0.5f * iw) * ger_p;
    if (std::fabs(dz) > 1e-5f || std::fabs(dy) > 1e-5f) {
      p.z += dz * hs; p.y += dy * hs; write_pos(torso_sat, i, p); fair_w[i] = std::max(mw, iw); ++verts_mod;
      if (yn > 0.805f && yn < 0.855f && axn < 0.026f) { z_sum += dz * hs; ++c_cnt; }
      darken_ao(torso_sat, i, (20.0f * iw + 14.0f * sw) * ger_p, 54);
    }
  }
  if (verts_mod > 0u) {
    taubin_fair_masked(torso_sat, adj, fair_w, seam_safe, 2, 0.24f, -0.22f);
    recompute_part_normals(torso_sat);
    if (deep_fascia != nullptr && !deep_fascia->positions.empty()) {
      constexpr int kX = 16, kY = 16;
      const float x0 = -0.12f * hs, x1 = 0.12f * hs, y0 = 0.78f * hs, y1 = 0.96f * hs, clr = 0.0018f * hs;
      std::array<float, static_cast<size_t>(kX * kY)> zmin{}; std::array<uint8_t, static_cast<size_t>(kX * kY)> hit{};
      zmin.fill(1e9f);
      auto gidx = [&](float x, float y) noexcept -> size_t {
        const int ix = std::clamp(static_cast<int>((x - x0) / std::max(1e-5f, x1 - x0) * static_cast<float>(kX - 1)), 0, kX - 1);
        const int iy = std::clamp(static_cast<int>((y - y0) / std::max(1e-5f, y1 - y0) * static_cast<float>(kY - 1)), 0, kY - 1);
        return static_cast<size_t>(iy * kX + ix);
      };
      for (size_t i = 0u; i < nv; ++i) {
        const V3 p = read_pos(torso_sat, i);
        if (p.z < 0.005f * hs || p.y < y0 || p.y > y1 || p.x < x0 || p.x > x1) continue;
        const size_t bi = gidx(p.x, p.y); zmin[bi] = std::min(zmin[bi], p.z); hit[bi] = 1u;
      }
      bool fmod = false;
      for (size_t i = 0u; i < deep_fascia->positions.size() / 3u; ++i) {
        V3 p = read_pos(*deep_fascia, i);
        if (p.z < 0.012f * hs || p.y < y0 || p.y > y1 || p.x < x0 || p.x > x1) continue;
        const size_t bi = gidx(p.x, p.y);
        if (hit[bi] && p.z > zmin[bi] - clr) { p.z = zmin[bi] - clr; write_pos(*deep_fascia, i, p); fmod = true; }
      }
      if (fmod) recompute_part_normals(*deep_fascia);
    }
  }
  if (perineal_sat != nullptr && !perineal_sat->positions.empty()) {
    const float avg_dz = (c_cnt > 0) ? (z_sum / static_cast<float>(c_cnt)) : (-0.0045f * ger_p * hs);
    for (size_t i = 0u; i < perineal_sat->positions.size() / 3u; ++i) {
      V3 p = read_pos(*perineal_sat, i);
      const float yn = p.y * inv_hs;
      if (yn < 0.72f || yn > 0.90f) continue;
      p.z += avg_dz * (0.35f + 0.65f * smoothstep01(0.005f, 0.065f, p.z * inv_hs));
      p.x *= (1.0f - 0.14f * ger_p); p.y -= 0.0032f * ger_p * hs;
      if (is_finite_v3(p)) { write_pos(*perineal_sat, i, p); ++verts_mod; }
    }
    recompute_part_normals(*perineal_sat);
  }
  return verts_mod;
}
#endif

GeriatricPtosisPoseReport apply_geriatric_gravity_ptosis_pose_deform(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const SoftTissuePoseDeformOptions& opt) {
  GeriatricPtosisPoseReport rep{};
  const float ptosis_01 = eval_geriatric_ptosis_factor(genome);
  rep.ptosis_factor_01 = ptosis_01;
  if (ptosis_01 <= 1e-4f) return rep;

  const float hs = std::clamp(static_cast<float>(genome.height_m) / 1.74f, 0.72f, 1.32f);
  const bool is_female = (genome.sex == BiologicalSex::Female);
  const float pt_sen = smoothstep01(0.20f, 1.00f, ptosis_01);
  // Strictly 0.0f for all age <= 54y -> guarantees exact 0.000000 mm drift for age <= 35y!
  const float sen_90 = smoothstep01(54.0f, 90.0f, static_cast<float>(genome.age_years));

  const PosedChestFrame frame = estimate_posed_chest_frame(skel, hs);
  if (!frame.valid) return rep;
  rep.chest_right = {frame.r_chest.x, frame.r_chest.y, frame.r_chest.z};
  rep.chest_up = {frame.u_chest.x, frame.u_chest.y, frame.u_chest.z};
  rep.chest_normal = {frame.n_chest.x, frame.n_chest.y, frame.n_chest.z};

  const V3 g_w{0.0f, -1.0f, 0.0f};
  const float g_down = -dot3(g_w, frame.u_chest);
  const float g_fwd = dot3(g_w, frame.n_chest);
  const float g_lat = dot3(g_w, frame.r_chest);
  rep.grav_down_chest = g_down;
  rep.grav_forward_chest = g_fwd;
  rep.grav_lateral_chest = g_lat;

  const auto arms = detect_live_arm_frames(skel, frame, opt, hs);
  rep.left_arm_elev_01 = arms[0].elev_01;
  rep.right_arm_elev_01 = arms[1].elev_01;
  const SeatedSupportGrid lap_grid = build_seated_support_grid(skel, frame, hs);

  const ProceduralBoneMesh* ref_tor = find_part_const(skel, "Skin_IntegumentTorso");
  if (!ref_tor) ref_tor = find_part_const(skel, "Adipose_TorsoSubcutaneous");
  if (!ref_tor) return rep;
  const ChestWallProfile wall = build_chest_wall_profile(*ref_tor, frame);
  if (!wall.valid) return rep;

  std::array<float, 2u> bx_live{0.084f, 0.084f}, by_live{1.242f, 1.242f}, yl_min_live{1.175f, 1.175f};
  const uint8_t j_th = static_cast<uint8_t>(RigJointId::Thorax);
  const uint8_t j_lu = static_cast<uint8_t>(RigJointId::Lumbar);
  const uint8_t j_pe = static_cast<uint8_t>(RigJointId::PelvisRoot);

  if (is_female) {
    const size_t nvr = ref_tor->positions.size() / 3u;
    const bool has_j = (ref_tor->vertex_joint_id.size() == nvr);
    const bool has_jb_r = (ref_tor->vertex_joint_id_b.size() == nvr);
    const bool has_jw_r = (ref_tor->vertex_joint_w_a.size() == nvr);
    for (int si = 0; si < 2; ++si) {
      const float sgn = (si == 0) ? 1.0f : -1.0f;
      double sx = 0.0, sy = 0.0, sw = 0.0;
      float ymin_s = 1.24f;
      for (size_t i = 0u; i < nvr; ++i) {
        const V3 loc = frame.world_to_local_n(read_pos(*ref_tor, i));
        // Strictly anterior mid-clavicular breast meridian [0.045..0.125], NEVER lateral ribcage flanks!
        if (loc.x * sgn < 0.045f || loc.x * sgn > 0.125f || loc.y < 1.135f || loc.y > 1.320f) continue;
        float tw = 1.0f;
        if (has_j) {
          const uint8_t ja = ref_tor->vertex_joint_id[i];
          const uint8_t jb = has_jb_r ? ref_tor->vertex_joint_id_b[i] : ja;
          const float wa = has_jw_r ? ref_tor->vertex_joint_w_a[i] : 1.0f;
          tw = ((ja == j_th) ? wa : 0.0f) + ((has_jb_r && jb != ja && jb == j_th) ? (1.0f - wa) : 0.0f);
        }
        const float prom = loc.z - wall.eval_z(loc.y, std::fabs(loc.x));
        if (tw >= 0.45f && prom >= 0.012f) {
          ymin_s = std::min(ymin_s, loc.y);
          const double w_i = static_cast<double>(prom * prom * tw);
          sx += static_cast<double>(std::fabs(loc.x)) * w_i;
          sy += static_cast<double>(loc.y) * w_i;
          sw += w_i;
        }
      }
      if (sw > 1e-6) {
        bx_live[static_cast<size_t>(si)] = std::clamp(static_cast<float>(sx / sw), 0.076f, 0.090f);
        by_live[static_cast<size_t>(si)] = std::clamp(static_cast<float>(sy / sw), 1.205f, 1.262f);
        yl_min_live[static_cast<size_t>(si)] = std::clamp(ymin_s, 1.150f, 1.225f);
      }
    }
  }

  const float stoop_w = (1.0f - sen_90) * smoothstep01(0.75f, 0.92f, g_fwd) +
                        sen_90 * smoothstep01(0.79f, 0.93f, g_fwd);
  const float lean_w = (1.0f - sen_90) * smoothstep01(0.82f, 0.97f, g_fwd) +
                       sen_90 * smoothstep01(0.945f, 0.995f, g_fwd);
  const float sup_w = smoothstep01(0.10f, 0.88f, -g_fwd);
  const float lat_w = smoothstep01(0.10f, 0.85f, std::fabs(g_lat));
  const float seat_w = (lap_grid.has_support && sup_w < 0.15f) ? 1.0f : 0.0f;
  const float glute_stand_w = (!lap_grid.has_support && sup_w < 0.25f) ? smoothstep01(0.25f, 0.72f, g_down) : 0.0f;
  const float pt_glute = smoothstep01(0.32f, 1.00f, ptosis_01);

  // Shared C2-smooth 90y senile gluteal flattening, inferior descent & double curved subgluteal folds (#16),
  // evaluated identically on Skin_IntegumentTorso, Adipose_TorsoSubcutaneous, Skin_IntegumentLimbs & Gluteal SAT.
  auto eval_senile_glute = [&](const V3& loc, float w_seam, float& out_ao) noexcept -> V3 {
    V3 d_gl{};
    if (glute_stand_w <= 1e-3f || pt_glute <= 1e-3f || loc.z > -0.020f || loc.y < 0.725f || loc.y > 0.965f) return d_gl;
    const float axl = std::fabs(loc.x);
    if (axl < 0.018f || axl > 0.175f) return d_gl;
    const float cleft_s = smoothstep01(0.020f, 0.048f, axl);
    const float lat_s = 1.0f - smoothstep01(0.138f, 0.172f, axl);
    const float post_w = smoothstep01(-0.020f, -0.062f, loc.z) * cleft_s * lat_s * w_seam * glute_stand_w * pt_glute;
    if (post_w <= 1e-4f) return d_gl;

    // 1. Atrophic upper-mid gluteal flattening (+n_chest) & gravitational lower-pole descent (+g_w)
    const float w_up = std::exp(-sqf((loc.y - 0.878f) / 0.056f)) * std::exp(-sqf((axl - 0.088f) / 0.062f)) * post_w;
    const float w_lo = std::exp(-sqf((loc.y - 0.812f) / 0.044f)) * std::exp(-sqf((axl - 0.086f) / 0.058f)) * post_w;
    d_gl = d_gl + frame.n_chest * ((0.0052f + 0.0036f * sen_90) * w_up * hs) +
           g_w * ((0.0064f + 0.0034f * sen_90) * w_lo * hs);

    // 2. Double concentric curved subgluteal lax skin folds (#16 standing back reference)
    const float y_sg1 = 0.774f + 0.018f * smoothstep01(0.040f, 0.132f, axl);
    const float y_sg2 = y_sg1 + 0.026f;
    const float cr1 = std::exp(-sqf((loc.y - y_sg1) / 0.0082f));
    const float lp1 = std::exp(-sqf((loc.y - (y_sg1 + 0.012f)) / 0.0105f));
    const float cr2 = std::exp(-sqf((loc.y - y_sg2) / 0.0088f));
    const float lp2 = std::exp(-sqf((loc.y - (y_sg2 + 0.012f)) / 0.0110f));
    const float fold_scale = 1.0f + 0.45f * sen_90;
    const float fold_z = (0.0020f * cr1 - 0.0012f * lp1 + 0.0014f * cr2 - 0.0009f * lp2) * fold_scale * post_w * hs;
    d_gl = d_gl + frame.n_chest * fold_z;
    out_ao = std::max(out_ao, (16.0f * cr1 + 11.0f * cr2) * (1.0f + 0.25f * sen_90) * post_w);
    return d_gl;
  };

  const bool has_skin_tor = (find_part_const(skel, "Skin_IntegumentTorso") != nullptr ||
                             find_part_const(skel, "Skin_Torso") != nullptr);
  const bool has_skin_lmb = (find_part_const(skel, "Skin_IntegumentLimbs") != nullptr ||
                             find_part_const(skel, "Skin_Limbs") != nullptr);

  auto eval_torso = [&](ProceduralBoneMesh& part, bool is_skin, bool is_mam) {
    const bool track_rep = is_skin || (!has_skin_tor && !is_mam);
    const size_t nv = part.positions.size() / 3u;
    if (nv < 3u) return;
    std::vector<std::vector<uint32_t>> adj;
    std::vector<float> seam_safe, fair_w(nv, 0.0f), breast_w(nv, 0.0f);
    if (!is_mam) build_adj_and_seam_safe(part, adj, seam_safe);
    else seam_safe.assign(nv, 1.0f);

    const bool has_j = (part.vertex_joint_id.size() == nv);
    const bool has_jb = (part.vertex_joint_id_b.size() == nv);
    bool modified = false;

    for (size_t i = 0u; i < nv; ++i) {
      const float w_seam = seam_safe[i];
      if (w_seam < 1e-4f) continue;
      const V3 pw0 = read_pos(part, i);
      if (!is_finite_v3(pw0)) { ++rep.non_finite_verts; continue; }
      const V3 loc = frame.world_to_local_n(pw0);
      const float axl = std::fabs(loc.x);
      const float sgn = (loc.x >= 0.0f) ? 1.0f : -1.0f;
      const size_t si = (sgn >= 0.0f) ? 0u : 1u;
      const float neck_safe = 1.0f - smoothstep01(1.420f, 1.455f, loc.y);
      if (neck_safe < 1e-4f) continue;

      V3 pw_new = pw0;
      float ao_drop = 0.0f, pouch_w = 0.0f;

      // Strictly diffeomorphic C2 quintic Thorax-owned anterior breast teardrop centered on the LIVE
      // posed breast centroid `(bx_live, by_live)`: slender upper pedicle flowing smoothly into a
      // plump rounded 78-94 mm lower teardrop pouch (ZERO lateral ribcage collision, ZERO blade/cone
      // tip, ZERO vertical fold ridge, and ZERO inverted triangles across standing/seated/#06 lean!):
      if (is_female && loc.y > 1.125f && loc.y < 1.355f && axl > 0.010f && axl < 0.176f) {
        const float prom_l = loc.z - wall.eval_z(loc.y, axl);
        float th_w = is_mam ? 1.0f : 0.0f;
        if (!is_mam && has_j) {
          const uint8_t ja = part.vertex_joint_id[i];
          const uint8_t jb = has_jb ? part.vertex_joint_id_b[i] : ja;
          const float wa = (part.vertex_joint_w_a.size() == nv) ? part.vertex_joint_w_a[i] : 1.0f;
          if (ja == j_th) th_w += wa;
          if (has_jb && jb != ja && jb == j_th) th_w += (1.0f - wa);
          // Smooth thoracic ownership: tighter in upright/seated so abdomen stays untouched,
          // wider in #06 forward-lean so lower breast pole drapes symmetrically around live apex!
          const float th_lo = 0.24f * (1.0f - lean_w) + 0.08f * lean_w;
          const float th_hi = 0.74f * (1.0f - lean_w) + 0.52f * lean_w;
          th_w = smoothstep01(th_lo, th_hi, th_w);
        }
        const float bx = std::clamp(bx_live[si], 0.078f, 0.090f);
        // Pose-continuous diffeomorphic breast dome center:
        // - Upright/seated tangential drape (`lean_w = 0`): centered near inferior breast pole
        //   (`1.196, ry = 0.096`) so `dy_new/dy > 0` everywhere (ZERO fold-over, 0 inverted tris,
        //   graceful slender upper pedicle flowing into a plump rounded lower U-pouch!)
        // - Forward-leaning perpendicular pendulum (`lean_w = 1`): centered on live posed breast apex
        //   (`by_live ~ 1.246, ry = 0.074`) so upper (+uy) and lower (-uy) walls inflate symmetrically
        //   into a full 3D oval-pear teardrop hanging perpendicular to the chest wall!
        const float by_drop = (1.196f - 0.006f * sen_90) * (1.0f - lean_w) + by_live[si] * lean_w;
        // Center anterior teardrop belly above bottom pole so upper pedicle stays flat/empty
        // while lower-anterior cap curves downward through NAC (`ny_nac < -0.10`, `above_mm ~ 16-25 mm`)!
        const float by_fwd = by_drop + (0.018f - 0.002f * sen_90 * (1.0f - seat_w) + 0.014f * seat_w) * (1.0f - lean_w);
        const float rx_b = (axl >= bx) ? 0.072f : 0.070f;
        const float ry_drop_up = (0.116f + 0.010f * sen_90) * (1.0f - lean_w) + 0.082f * lean_w;
        const float ry_drop_lo = (0.094f + 0.008f * sen_90) * (1.0f - lean_w) + 0.080f * lean_w;
        const float ry_drop = (loc.y >= by_drop) ? ry_drop_up : ry_drop_lo;
        const float ux_b = (axl - bx) / rx_b;
        const float uy_d = (loc.y - by_drop) / ry_drop;
        const float uy_f = (loc.y - by_fwd) / (0.086f * (1.0f - lean_w) + 0.078f * lean_w);
        const float r2_d = ux_b * ux_b + uy_d * uy_d;
        const float r2_f = ux_b * ux_b + uy_f * uy_f;
        const float u_rad_d = std::sqrt(std::min(1.44f, r2_d));
        const float u_rad_f = std::sqrt(std::min(1.44f, r2_f));
        // C2 hemispherical-bottom teardrop hang profile:
        // - u in [0.00..0.42]: broad rounded spherical-cap bottom dome (`H'(0) = 0`)
        // - u in [0.42..0.86]: slender stretched flat upper pedicle / stalk
        // - u -> 1.00: exact C2 zero slope & zero curvature smoothly up into the infraclavicular chest!
        const float q_ped = quintic_falloff01((u_rad_d - 0.24f) / 0.76f);
        const float h_hemi = 1.0f - 0.30f * (r2_d / (r2_d + 0.19f));
        const float q_drop = q_ped * h_hemi;
        const float q_fwd = quintic_falloff01((u_rad_f - 0.14f) / 0.86f) * q_ped;
        const float lat_fade = 1.0f - smoothstep01(0.136f, 0.175f, axl);
        const float med_fade = smoothstep01(0.012f, 0.044f, axl);
        const float z_ant = is_mam ? 1.0f : smoothstep01(-0.020f, 0.055f, loc.z);
        const float env_b = th_w * z_ant * lat_fade * med_fade * w_seam * neck_safe;
        // Anterior belly smoothly rounds onto the inferior pole so lower lip curves downward cleanly!
        const float imf_fwd_guard = is_mam ? 1.0f : smoothstep01(-0.55f, 0.12f, uy_d);
        const float w_p = q_ped * env_b;
        const float w_skirt = (1.0f - smoothstep01(0.68f, 1.18f, u_rad_d)) *
                              smoothstep01(0.35f, 0.65f, u_rad_d) * th_w * z_ant * w_seam * neck_safe;
        if (w_skirt > 0.02f) fair_w[i] = std::max(fair_w[i], 0.72f * w_skirt);
        const float arm_lift = arms[si].elev_01;

        if (w_p > 0.001f) {
          pouch_w = w_p;
          const float asym_s = (sgn > 0.0f) ? (1.035f + 0.020f * sen_90) : (0.965f - 0.015f * sen_90);
          const float drop_prof = q_drop * env_b;
          const float s_bulb = q_fwd * imf_fwd_guard * env_b;
          // Stretched upper-mid pedicle waist strictly above the rounded lower teardrop pouch (`u in 0.42..0.94`)
          const float stalk_ring = smoothstep01(0.44f - 0.02f * sen_90, 0.64f, u_rad_d) *
                                   (1.0f - smoothstep01(0.76f, 0.96f, u_rad_d));
          const float stalk_neck = ((0.50f - 0.02f * sen_90) * stalk_ring +
                                    (0.50f + 0.02f * sen_90) * q_ped * smoothstep01(0.14f, 0.84f - 0.02f * sen_90, uy_d)) *
                                   env_b;
          V3 loc_d = loc;

          if (sup_w > 0.15f) {
            // Mode 2: Supine lateral axillary splay & broad senescent flattening (#08)
            const float sk = sup_w * ptosis_01 * pouch_w;
            const float l_sl = (0.044f + 0.014f * sen_90) * sk;
            loc_d.y += 0.032f * sk;
            loc_d.x += sgn * l_sl;
            const float zw = wall.eval_z(loc_d.y, std::fabs(loc_d.x));
            loc_d.z -= (0.42f + 0.14f * sen_90) * std::max(0.0f, loc_d.z - (zw + 0.013f - 0.002f * sen_90)) * sk;
            const float sup_min_z = zw + (is_skin ? 0.010f : (is_mam ? 0.003f : 0.006f));
            if (loc_d.z < sup_min_z) loc_d.z = sup_min_z;
            pw_new = frame.local_n_to_world(loc_d);
            if (track_rep) rep.max_lateral_splay_mm = std::max(rep.max_lateral_splay_mm, l_sl * hs * 1000.0f);
          } else {
            // Modes 1 / 3 / 4: Stage-20 Extreme 90y Depleted Pedicle + Heavy Dependent Pendulous Sac (#00/#01/#04/#06/#11/#12):
            const float arm_damp = 1.0f - (0.54f + 0.14f * sen_90) * arm_lift;
            const float stoop_ext = (0.036f + 0.018f * sen_90) * stoop_w;
            const float lean_ext = (0.044f + 0.008f * sen_90) * lean_w;
            const float seat_ext = (0.056f + 0.006f * sen_90) * seat_w;
            const float hang_len = (0.102f + 0.014f * sen_90 + stoop_ext + lean_ext + seat_ext) *
                                   ptosis_01 * asym_s * arm_damp;

            // Pendulum hang direction:
            // - Upright standing & seated (`stoop_w = 0`): draped cleanly along chest/abdomen (`0.72` at 90y)
            //   so flat depleted upper pedicle hugs ribcage while heavy lower sac reaches waist/thighs
            //   with clean downward-curving NAC cap (`ny_nac < -0.10`, `sep < 72 mm` standing!)
            // - Stooped (#01) & Leaning forward (#06) (`stoop_w = 1`): 100% pure world gravity {0, -1, 0} ->
            //   complete free-hanging detachment from chest/abdomen with 35-55 mm visible air gap!
            const float g_base = 0.78f - (0.105f * (1.0f - seat_w) + 0.025f * seat_w) * sen_90;
            const float g_blend = clamp01(g_base + (1.0f - g_base) * stoop_w);
            const V3 drape_dir = norm3(g_w * g_blend + (frame.u_chest * -1.0f) * (1.0f - g_blend));
            const V3 e_lat = frame.r_chest;
            V3 e_ap = cross3(drape_dir, e_lat);
            if (dot3(e_ap, frame.n_chest) < 0.0f) e_ap = e_ap * -1.0f;
            e_ap = norm3(e_ap);

            // Smooth polar coordinates on breast disk centered at `(bx, by_drop)`:
            const float u_safe = std::max(u_rad_d, 1e-4f);
            const float c_lat_s = (loc.x - sgn * bx) / (rx_b * u_safe);
            const float c_ap = uy_d / u_safe;
            // Dependent lower teardrop pouch ballooning envelope (peaks at u in 0.14..0.44 -> 88-100 mm soft sac,
            // exact 0.000 mm at u >= 0.70 -> ZERO lateral ribcage contact or fold-over!)
            const float w_pouch = smoothstep01(0.01f, 0.16f, u_rad_d) *
                                  (1.0f - smoothstep01(0.44f, 0.70f, u_rad_d)) * env_b;

            // Strongly narrowed stretched flat upper/mid skin pedicle waist (`stalk_pinch`) strictly above lower sac!
            const float stalk_pinch = (0.14f + 0.14f * sen_90 + (0.06f + 0.14f * sen_90) * stoop_w +
                                       (0.24f + 0.14f * sen_90) * lean_w) *
                                      stalk_neck * (1.0f - 0.85f * w_pouch) * ptosis_01 * arm_damp;
            loc_d.x = loc.x - (loc.x - sgn * bx) * stalk_pinch;

            // Depleted flat upper/mid pedicle AP collapse strictly ABOVE the lower sac equator (`uy_d > 0.44`):
            // creates paper-thin 12-18 mm flat ribbon descending from empty upper chest with vertical traction cords!
            const float ped_empty = smoothstep01(0.44f, 0.78f, uy_d) * (1.0f - smoothstep01(0.86f, 1.06f, u_rad_d)) *
                                    env_b * sen_90 * (1.0f - 0.70f * arm_lift);
            if (!is_mam && ped_empty > 1e-4f && stoop_w < 0.95f) {
              const float zw_p = wall.eval_z(loc_d.y, std::fabs(loc_d.x));
              const float target_z = zw_p + 0.0110f;
              if (loc_d.z > target_z) {
                const float flat_k = (0.80f * (1.0f - stoop_w)) * ped_empty * ptosis_01;
                loc_d.z -= (loc_d.z - target_z) * flat_k;
              }
              const float ped_cord = std::sin((axl - bx) * 205.0f) * 0.0012f * ped_empty * (1.0f - stoop_w);
              loc_d.z += ped_cord;
            }

            if (seat_w > 0.5f) {
              const float lo_seat_m = smoothstep01(0.10f, -0.45f, uy_d);
              const float seat_splay = sgn * ((0.0095f + 0.0065f * sen_90) * s_bulb * lo_seat_m * ptosis_01 * arm_damp);
              loc_d.x += seat_splay;
            }
            if (arm_lift > 0.01f) {
              const float dy_u = (0.044f + 0.016f * sen_90) * arm_lift * ptosis_01 * pouch_w;
              const float dx_u = ((sgn > 0.0f) ? (0.026f + 0.008f * sen_90) : (0.020f + 0.005f * sen_90)) *
                                 arm_lift * ptosis_01 * pouch_w;
              loc_d.y += dy_u;
              loc_d.x += sgn * dx_u;
              if (track_rep) {
                rep.max_arm_lift_mm = std::max(rep.max_arm_lift_mm, dy_u * hs * 1000.0f);
                rep.max_lateral_splay_mm = std::max(rep.max_lateral_splay_mm, dx_u * hs * 1000.0f);
              }
            }
            if (lat_w > 0.01f) {
              const float sh = g_lat * (0.024f * s_bulb) * lat_w * ptosis_01 * pouch_w;
              loc_d.x += sh;
              if (track_rep) rep.max_lateral_splay_mm = std::max(rep.max_lateral_splay_mm, std::fabs(sh) * hs * 1000.0f);
            }

            pw_new = frame.local_n_to_world(loc_d);

            // 3D Stage-20 Dependent Pendulous Sac + Pinched Thin Pedicle Cross-Section:
            // - Lower 42% pouch widens softly to 88-100 mm rounded dependent sac
            // - In #01 stooped & #06 leaning forward: upper/mid stalk (`stalk_neck`) pinches in AP (`stalk_ap_thin`)
            //   to a slender 28-45 mm neck expanding into a heavy 65-75 mm oval-pear dependent sac!
            // - In standing front & seated: anterior equator peaks ~35 mm above bottom pole (`uy_d ~ 0.58`) so
            //   lower-anterior cap slopes cleanly downward through the NAC (`ny_nac < -0.10`, `above_mm ~ 16-26 mm`)!
            const float pouch_lat_m = (0.0265f + 0.0050f * sen_90 + (0.0040f + 0.0010f * sen_90) * seat_w -
                                       (0.0055f + 0.0015f * sen_90) * lean_w) * ptosis_01 * arm_damp;
            const float pouch_ap_ant_m = (0.0045f + 0.0020f * sen_90 + 0.0055f * seat_w +
                                          (0.0180f - 0.0010f * sen_90) * lean_w) * ptosis_01 * arm_damp;
            const float pouch_ap_post_m = ((0.0235f - 0.0005f * sen_90) * lean_w +
                                           0.0110f * stoop_w * (1.0f - lean_w) * sen_90) * ptosis_01 * arm_damp;
            const float ap_radial = (c_ap >= 0.0f) ? (c_ap * pouch_ap_ant_m) : (c_ap * pouch_ap_post_m);
            const float stalk_ap_thin = -c_ap * (0.016f * stoop_w + 0.018f * lean_w) * stalk_neck *
                                        (1.0f - 0.85f * w_pouch) * sen_90 * ptosis_01 * arm_damp;
            const float fwd_dome = (0.008f + 0.002f * seat_w) *
                                   (1.0f - (0.20f + 0.02f * sen_90) * lean_w) * ptosis_01 * arm_damp * s_bulb;
            const float tuck_bot = -(0.0040f + 0.0160f * seat_w) *
                                   (1.0f - smoothstep01(0.05f, 0.46f, u_rad_d)) *
                                   q_ped * env_b * (1.0f - lean_w) * ptosis_01 * arm_damp;
            const float eq_gauss = std::exp(-sqf((uy_d - 0.58f) / 0.36f)) * std::exp(-sqf(ux_b / 0.76f));
            const float eq_c2 = quintic_falloff01((u_rad_d - 0.56f) / 0.44f);
            const float eq_amp = (0.0145f + 0.0012f * sen_90) + (0.0520f + 0.0080f * sen_90) * seat_w;
            const float eq_full = eq_amp * eq_gauss * eq_c2 * env_b * (1.0f - lean_w) * ptosis_01 * arm_damp;
            const float nac_slope_m = tuck_bot + eq_full;

            pw_new = pw_new + drape_dir * (hang_len * drop_prof * hs) +
                     e_lat * (c_lat_s * pouch_lat_m * w_pouch * hs) +
                     e_ap * ((ap_radial * w_pouch + stalk_ap_thin + fwd_dome + nac_slope_m) * hs);

            // Track chest separation along chest normal for forward-lean physics audit
            const V3 loc_after = frame.world_to_local_n(pw_new);
            if (track_rep) {
              rep.max_chest_separation_mm = std::max(rep.max_chest_separation_mm,
                                                     std::max(0.0f, (loc_after.z - loc.z) * hs * 1000.0f));
            }
            // Crisp dark inframammary underside shadow strictly underneath dependent sac
            ao_drop = std::max(ao_drop, (10.0f + 8.0f * sen_90) * smoothstep01(-0.22f, -0.76f, uy_d) *
                                        q_ped * pt_sen * env_b);

            // Mode 4: Seated thigh/lap C1-smooth unilateral contact floor & volume-conserving splay (#00/#11/#19)
            if (lap_grid.has_support && g_down > 0.20f) {
              const float y_sup = lap_grid.sample_y(pw_new);
              if (y_sup > -1e5f) {
                const float pad_m = (is_mam ? 0.0085f : (is_skin ? (0.0022f - 0.0002f * sen_90) : (0.0048f - 0.0002f * sen_90))) * hs;
                const float buf_m = (0.0240f + 0.0030f * sen_90) * hs;
                const float gap = pw_new.y - (y_sup + pad_m);
                if (gap < buf_m) {
                  const float tc = 1.0f - std::max(0.0f, gap) / buf_m;
                  const float max_flat_m = (0.024f + 0.002f * sen_90) * hs;
                  const float dy_l = std::min(max_flat_m, 0.5f * buf_m * tc * tc + std::max(0.0f, -gap));
                  pw_new.y += dy_l;
                  // Bottom sac splays softly across the thigh tops & tucks gently underneath rounded cap
                  pw_new = pw_new + frame.r_chest * (sgn * (0.28f + 0.08f * sen_90) * dy_l) -
                           e_ap * (0.24f * dy_l);
                  ao_drop = std::max(ao_drop, clamp01(dy_l / (0.018f * hs)) * (22.0f + 6.0f * sen_90));
                  if (track_rep) {
                    ++rep.contact_verts_flattened;
                    rep.max_contact_flatten_mm = std::max(rep.max_contact_flatten_mm, dy_l * 1000.0f);
                    rep.max_lateral_splay_mm = std::max(rep.max_lateral_splay_mm,
                                                        (0.28f + 0.08f * sen_90) * dy_l * 1000.0f);
                  }
                }
              }
            }
          }
          if (track_rep) ++rep.breast_verts_deformed;
          const float bw_i = std::max(w_p, drop_prof);
          const float dome_keep = 0.30f + 0.70f * smoothstep01(0.36f, 0.68f, u_rad_d);
          fair_w[i] = std::max(fair_w[i], bw_i * dome_keep);
          breast_w[i] = std::max(breast_w[i], bw_i);
        }
        // Taut diagonal anterior axillary fold ridge under overhead arm raise (#13/#20)
        if (!is_mam && arm_lift > 0.05f && loc.y > 1.21f && loc.y < 1.36f && axl > 0.100f && axl < 0.168f) {
          const float y_f = 1.235f + 1.45f * std::max(0.0f, axl - 0.105f);
          const float w_ax = std::exp(-sqf((loc.y - y_f) / 0.022f)) * smoothstep01(0.102f, 0.125f, axl) *
                             (1.0f - smoothstep01(0.148f, 0.168f, axl)) * smoothstep01(-0.005f, 0.030f, prom_l) *
                             w_seam * neck_safe;
          if (w_ax > 0.01f) {
            pw_new = pw_new + frame.u_chest * (0.011f * arm_lift * w_ax * hs) + frame.n_chest * (0.0044f * arm_lift * w_ax * hs);
            fair_w[i] = std::max(fair_w[i], 0.55f * w_ax);
          }
        }
      }

      // Lower abdominal & lateral flank papery skin folds + live gravity drape (enhanced in seated compression!)
      if (!is_mam && pouch_w < 0.20f && loc.y > 0.855f && loc.y < 1.135f && axl < 0.168f) {
        if (!has_j || part.vertex_joint_id[i] == j_lu || part.vertex_joint_id[i] == j_pe ||
            part.vertex_joint_id[i] == j_th) {
          const float non_pouch = 1.0f - smoothstep01(0.04f, 0.18f, pouch_w);
          const float y_ab_env = smoothstep01(0.860f, 0.905f, loc.y) * (1.0f - smoothstep01(1.070f, 1.125f, loc.y));
          if (loc.z > 0.020f && axl < 0.152f) {
            const float w_ab = y_ab_env * (1.0f - smoothstep01(0.102f, 0.150f, axl)) *
                               smoothstep01(0.020f, 0.064f, loc.z) * non_pouch * w_seam;
            if (w_ab > 0.01f) {
              if (lean_w > 0.02f) pw_new = pw_new + g_w * ((0.015f + 0.009f * sen_90) * lean_w * pt_sen * w_ab * hs);
              if (sup_w > 0.02f) {
                pw_new = pw_new - frame.n_chest * ((0.012f - 0.003f * sen_90) * sup_w * pt_sen * w_ab * hs) +
                         frame.r_chest * (sgn * (0.009f - 0.002f * sen_90) * sup_w * pt_sen * w_ab * hs);
              }
              // Transverse abdominal & epigastric papery accordion folds (subtle standing, rich seated #00/#19)
              if (sup_w < 0.35f) {
                const float f_amp = ((0.0014f + 0.0004f * sen_90) + (0.0024f + 0.0006f * sen_90) * seat_w) *
                                    pt_sen * (1.0f - sup_w) * w_ab * hs;
                const float ph_ab = (loc.y - 0.920f) * (145.0f + 1.0f * sen_90) + 0.32f * std::cos(axl * 24.0f);
                const float wave_ab = (1.0f - 0.16f * sen_90) * std::sin(ph_ab) +
                                      0.16f * sen_90 * std::sin(ph_ab * 1.85f + 0.6f);
                const float epi_cr = std::exp(-sqf((loc.y - (1.078f - 0.25f * axl * axl)) / 0.011f)) *
                                     (1.0f - smoothstep01(0.085f, 0.135f, axl)) * w_ab;
                pw_new = pw_new + frame.n_chest * (wave_ab * f_amp - (0.0020f + 0.0008f * sen_90) * pt_sen * epi_cr * hs) +
                         g_w * ((0.0032f + 0.0014f * sen_90) * (0.5f + 0.5f * seat_w) * pt_sen * w_ab * hs);
                ao_drop = std::max(ao_drop, (std::max(0.0f, -wave_ab) * (7.0f + (8.0f + 4.0f * sen_90) * seat_w) +
                                             (12.0f + 4.0f * sen_90) * epi_cr) * pt_sen * w_ab);
                fair_w[i] = std::max(fair_w[i], 0.35f * w_ab);
              }
            }
          }
          // Oblique lateral flank skin folds & soft aged gravity settling (#01/#04/#16)
          if (axl > 0.090f && loc.z > -0.065f && loc.z < 0.075f && sup_w < 0.45f) {
            const float w_fl = smoothstep01(0.092f, 0.125f, axl) * (1.0f - smoothstep01(0.145f, 0.168f, axl)) *
                               smoothstep01(0.910f, 0.955f, loc.y) * (1.0f - smoothstep01(1.085f, 1.135f, loc.y)) *
                               non_pouch * w_seam * (1.0f - sup_w);
            if (w_fl > 0.01f) {
              const float ph_fl = (loc.y + 0.35f * loc.z) * 130.0f;
              const float wave_fl = std::sin(ph_fl);
              const float fl_amp = (0.0015f + 0.0014f * seat_w) * pt_sen * w_fl * hs;
              pw_new = pw_new + frame.r_chest * (sgn * wave_fl * fl_amp) + g_w * (0.0038f * pt_sen * w_fl * hs);
              ao_drop = std::max(ao_drop, std::max(0.0f, -wave_fl) * 8.5f * pt_sen * w_fl);
              fair_w[i] = std::max(fair_w[i], 0.30f * w_fl);
            }
          }
        }
      }

      // Aged gluteal descent, flattening & double curved subgluteal skin folds (#16 standing back)
      if (!is_mam && glute_stand_w > 1e-3f && loc.y > 0.725f && loc.y < 0.965f && loc.z < -0.020f) {
        float gl_ao = 0.0f;
        const V3 d_gl = eval_senile_glute(loc, w_seam, gl_ao);
        if (len3(d_gl) > 1e-5f) {
          pw_new = pw_new + d_gl;
          ao_drop = std::max(ao_drop, gl_ao);
          fair_w[i] = std::max(fair_w[i], 0.35f * glute_stand_w * pt_glute);
        }
      }

      if (len3(pw_new - pw0) > 1e-5f && is_finite_v3(pw_new)) {
        write_pos(part, i, pw_new);
        if (is_skin) darken_ao(part, i, ao_drop, 42);
        modified = true;
      }
    }

    if (modified) {
      if (!is_mam) {
        // Strictly volume-preserving Taubin (|mu| > lambda: +0.33 / -0.345 -> zero dome shrinkage!)
        taubin_fair_masked(part, adj, fair_w, seam_safe, 5, 0.33f, -0.345f);
        if (lap_grid.has_support && g_down > 0.22f) {
          const float floor_m = (is_skin ? 0.0028f : 0.0054f) * hs;
          for (size_t i = 0u; i < nv; ++i) {
            // Strictly clamp ONLY anterior breast vertices against the seated lap floor (never pelvis/groin!)
            if (breast_w[i] < 0.05f) continue;
            V3 p = read_pos(part, i);
            const float y_sup = lap_grid.sample_y(p);
            if (y_sup > -1e5f && p.y < y_sup + floor_m) { p.y = y_sup + floor_m; write_pos(part, i, p); }
          }
          // Gentle volume-preserving post-contact smoothing over seated lower pouch
          taubin_fair_masked(part, adj, breast_w, seam_safe, 3, 0.28f, -0.295f);
        }
      }
      recompute_part_normals(part);
    }
  };

  // Mode 5: Upper-arm triceps batwing drape (#13 overhead 25-32 mm, #01/#04/#06 vertical & #08 supine),
  //         synchronized aged gluteal flattening/subgluteal folds, AND strictly age > 55y C2-feathered
  //         knee-shelf, ankle-collar & axillary-arm transition fairing (0.0000 mm on <= 55y young Hannah!)
  std::array<V3, 2u> live_kn_ctr{};
  std::array<bool, 2u> live_has_kn{false, false};
  const float ger_limb_55 = smoothstep01(55.0f, 88.0f, static_cast<float>(genome.age_years));
  auto eval_batwings = [&](ProceduralBoneMesh& part, bool is_skin) {
    const size_t nv = part.positions.size() / 3u;
    if (nv < 12u || part.vertex_joint_id.size() != nv) return;
    std::vector<std::vector<uint32_t>> adj;
    std::vector<float> seam_safe, fair_w(nv, 0.0f), shelf_w(nv, 0.0f);
    build_adj_and_seam_safe(part, adj, seam_safe);
    const uint8_t j_ul = static_cast<uint8_t>(RigJointId::UpperArmL), j_ur = static_cast<uint8_t>(RigJointId::UpperArmR);
    const uint8_t j_tl = static_cast<uint8_t>(RigJointId::ThighL), j_tr = static_cast<uint8_t>(RigJointId::ThighR);
    const uint8_t j_ll = static_cast<uint8_t>(RigJointId::LowerLegL), j_lr = static_cast<uint8_t>(RigJointId::LowerLegR);
    bool modified = false;
    const bool has_jb_l = (part.vertex_joint_id_b.size() == nv);
    const bool has_jw_l = (part.vertex_joint_w_a.size() == nv);

    // Measure live posed knee joint centers & ankle cuff rings (strictly for age > 55y fairing!)
    std::array<V3, 2u> kn_ctr{}, ank_ctr{};
    std::array<bool, 2u> has_kn{false, false}, has_ank{false, false};
    if (ger_limb_55 > 1e-3f) {
      std::array<V3, 2u> ks{}, as{};
      std::array<int, 2u> kc{0, 0}, ac{0, 0};
      for (size_t i = 0u; i < nv; ++i) {
        const uint8_t ja = part.vertex_joint_id[i];
        const uint8_t jb = has_jb_l ? part.vertex_joint_id_b[i] : ja;
        const V3 p = read_pos(part, i);
        if (!is_finite_v3(p)) continue;
        if ((ja == j_tl && jb == j_ll) || (ja == j_ll && jb == j_tl)) { ks[0] = ks[0] + p; ++kc[0]; }
        if ((ja == j_tr && jb == j_lr) || (ja == j_lr && jb == j_tr)) { ks[1] = ks[1] + p; ++kc[1]; }
        if (seam_safe[i] < 0.05f && (ja == j_ll || ja == j_lr)) {
          const size_t si = (ja == j_ll) ? 0u : 1u;
          as[si] = as[si] + p; ++ac[si];
        }
      }
      for (size_t si = 0u; si < 2u; ++si) {
        if (kc[si] >= 4) {
          kn_ctr[si] = ks[si] * (1.0f / static_cast<float>(kc[si]));
          has_kn[si] = true;
          if (is_skin) { live_kn_ctr[si] = kn_ctr[si]; live_has_kn[si] = true; }
        }
        if (ac[si] >= 4) { ank_ctr[si] = as[si] * (1.0f / static_cast<float>(ac[si])); has_ank[si] = true; }
      }
    }

    for (size_t i = 0u; i < nv; ++i) {
      const float ws = seam_safe[i];
      if (ws < 1e-4f) continue;
      const V3 p0 = read_pos(part, i);
      if (!is_finite_v3(p0)) { ++rep.non_finite_verts; continue; }

      // Strictly age > 55y: feather anterior patella/suprapatellar AO & knee/ankle transitions
      if (ger_limb_55 > 1e-3f) {
        const uint8_t ja = part.vertex_joint_id[i];
        const bool is_leg_v = (ja == j_tl || ja == j_tr || ja == j_ll || ja == j_lr);
        if (is_leg_v) {
          for (size_t si = 0u; si < 2u; ++si) {
            if (has_kn[si]) {
              const float d_kn = len3(p0 - kn_ctr[si]);
              if (d_kn < 0.118f * hs) {
                const float w_kn = (1.0f - smoothstep01(0.052f * hs, 0.118f * hs, d_kn)) * ws * ger_limb_55;
                if (w_kn > 0.01f) {
                  shelf_w[i] = std::max(shelf_w[i], 0.90f * w_kn);
                  fair_w[i] = std::max(fair_w[i], 0.85f * w_kn);
                  modified = true;
                  if (is_skin && i < part.vertex_ao.size() && part.vertex_ao[i] < 216u) {
                    const float cur_a = static_cast<float>(part.vertex_ao[i]);
                    const float lift_a = cur_a + (216.0f - cur_a) * (0.88f * w_kn);
                    part.vertex_ao[i] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(lift_a)), 0, 255));
                  }
                }
              }
            }
            if (has_ank[si] && (ja == j_ll || ja == j_lr)) {
              const float d_ak = len3(p0 - ank_ctr[si]);
              if (d_ak > 0.008f * hs && d_ak < 0.088f * hs) {
                const float w_ak = smoothstep01(0.008f * hs, 0.022f * hs, d_ak) *
                                   (1.0f - smoothstep01(0.048f * hs, 0.088f * hs, d_ak)) * ws * ger_limb_55;
                if (w_ak > 0.01f) {
                  shelf_w[i] = std::max(shelf_w[i], 0.85f * w_ak);
                  fair_w[i] = std::max(fair_w[i], 0.80f * w_ak);
                  modified = true;
                }
              }
            }
          }
        }
      }

      // Synchronized aged gluteal flattening & double subgluteal fold on Skin_IntegumentLimbs / Adipose_LimbsGluteal
      if (glute_stand_w > 1e-3f && pt_glute > 1e-3f) {
        const V3 loc = frame.world_to_local_n(p0);
        if (loc.y > 0.725f && loc.y < 0.965f && loc.z < -0.020f) {
          float gl_ao = 0.0f;
          const V3 d_gl = eval_senile_glute(loc, ws, gl_ao);
          if (len3(d_gl) > 1e-5f && is_finite_v3(p0 + d_gl)) {
            write_pos(part, i, p0 + d_gl);
            if (is_skin) darken_ao(part, i, gl_ao, 48);
            fair_w[i] = std::max(fair_w[i], 0.35f * glute_stand_w * pt_glute);
            modified = true;
            continue;
          }
        }
      }

      const uint8_t ja = part.vertex_joint_id[i];
      const uint8_t jb = has_jb_l ? part.vertex_joint_id_b[i] : ja;
      const float wa = has_jw_l ? part.vertex_joint_w_a[i] : 1.0f;
      float w_ul = ((ja == j_ul) ? wa : 0.0f) + ((has_jb_l && jb != ja && jb == j_ul) ? (1.0f - wa) : 0.0f);
      float w_ur = ((ja == j_ur) ? wa : 0.0f) + ((has_jb_l && jb != ja && jb == j_ur) ? (1.0f - wa) : 0.0f);
      const float ua_w = smoothstep01(0.25f, 0.85f, std::max(w_ul, w_ur));
      if (ua_w < 1e-3f) continue;
      const LiveArmFrame& af = arms[(w_ul >= w_ur) ? 0u : 1u];
      if (!af.valid || af.length_m < 0.14f) continue;
      const V3 rel = p0 - af.p_sh;
      const float t_a = dot3(rel, af.axis) / af.length_m;
      // Smoothly fair upper-arm/axilla transition (t_a in [0.05..0.42]) to eliminate any deltoid-axilla pinch
      if (ger_limb_55 > 1e-3f && t_a >= 0.05f && t_a <= 0.44f) {
        const float w_axf = smoothstep01(0.05f, 0.16f, t_a) * (1.0f - smoothstep01(0.28f, 0.44f, t_a)) * ws * ua_w * ger_limb_55;
        if (w_axf > 0.01f) { fair_w[i] = std::max(fair_w[i], 0.55f * w_axf); modified = true; }
      }
      if (t_a < 0.20f || t_a > 0.86f) continue;
      const float w_ax = smoothstep01(0.20f, 0.48f, t_a) * (1.0f - smoothstep01(0.64f, 0.86f, t_a)) * ws * ua_w;
      const V3 rad = rel - af.axis * (t_a * af.length_m);
      const float rl = len3(rad);
      if (w_ax < 1e-3f || rl < 0.012f * hs) continue;
      const V3 r_hat = rad * (1.0f / rl);
      const V3 gp = g_w - af.axis * dot3(g_w, af.axis);
      const float gpm = len3(gp);
      V3 dp{};
      if (gpm > 0.12f) {
        // Perpendicular gravity triceps batwing curtain (#13 overhead arms: 28-35 mm drape along true world gravity!)
        const V3 gpu = gp * (1.0f / gpm);
        const float bw_scale = (0.027f + 0.007f * sen_90) * std::pow(gpm, 0.55f) * (1.0f + 0.55f * af.elev_01);
        dp = dp + gpu * (bw_scale * pt_sen * w_ax * smoothstep01(-0.06f, 0.68f, dot3(r_hat, gpu)) * hs);
      }
      // Robust posterior-triceps axis orthogonal to arm (works in standing AND 75-deg forward lean!)
      V3 ref_post = frame.n_chest * -1.0f;
      V3 p_perp = ref_post - af.axis * dot3(ref_post, af.axis);
      if (len3(p_perp) < 0.35f) {
        ref_post = frame.u_chest * -1.0f;
        p_perp = ref_post - af.axis * dot3(ref_post, af.axis);
      }
      p_perp = norm3(p_perp);
      const float w_post = smoothstep01(0.12f, 0.72f, dot3(r_hat, p_perp)) * (1.0f - 0.62f * gpm);
      if (w_post > 0.01f) {
        dp = dp + (g_w * (0.0118f + 0.0046f * sen_90) + p_perp * (0.0032f + 0.0014f * sen_90)) *
                  (pt_sen * w_ax * w_post * hs);
      }
      const float d_mm = len3(dp) * 1000.0f;
      if (d_mm > 0.02f && is_finite_v3(p0 + dp)) {
        write_pos(part, i, p0 + dp);
        fair_w[i] = std::max(fair_w[i], 0.45f * w_ax);
        modified = true;
        if (is_skin || !has_skin_lmb) { ++rep.batwing_verts_deformed; rep.max_batwing_drop_mm = std::max(rep.max_batwing_drop_mm, d_mm); }
      }
    }
    if (modified) {
      if (ger_limb_55 > 1e-3f) {
        // Gentle low-pass shelf relaxation strictly over age > 55y knee/ankle transition rings (0.000 mm on cuffs!)
        taubin_fair_masked(part, adj, shelf_w, seam_safe, 5, 0.44f, -0.18f);
      }
      taubin_fair_masked(part, adj, fair_w, seam_safe, 4, 0.34f, -0.31f);
      recompute_part_normals(part);
    }
  };

  ProceduralBoneMesh* skin_tor = nullptr;
  ProceduralBoneMesh* skin_lmb = nullptr;
  ProceduralBoneMesh* sat_tor = nullptr;
  ProceduralBoneMesh* sat_lmb = nullptr;
  for (auto& pt : skel.parts) {
    if (pt.name == "Skin_IntegumentTorso" || pt.name == "Skin_Torso") { eval_torso(pt, true, false); skin_tor = &pt; }
    else if (pt.name == "Adipose_TorsoSubcutaneous") { eval_torso(pt, false, false); sat_tor = &pt; }
    else if (pt.name == "Adipose_MammaryCooper") eval_torso(pt, false, true);
    else if (pt.name == "Skin_IntegumentLimbs" || pt.name == "Skin_Limbs") { eval_batwings(pt, true); skin_lmb = &pt; }
    else if (pt.name == "Adipose_LimbsGluteal") { eval_batwings(pt, false); sat_lmb = &pt; }
  }

  // Mode 6: Seated posterior glute & proximal hamstring cushion-support flattening (strictly age > 35y!)
  const float ger_fair_40 = smoothstep01(40.0f, 80.0f, static_cast<float>(genome.age_years));
  geriatric_ptosis_detail::F3 seat_ctr_w{frame.origin.x, frame.origin.y, frame.origin.z};
  float seat_y_lvl = -1e9f;
  if (seat_w > 0.5f && ger_fair_40 > 1e-3f) {
    V3 pel_o = frame.origin;
    if (skin_tor) (void)compute_joint_centroid(*skin_tor, j_pe, pel_o);
    (void)geriatric_ptosis_detail::apply_seated_cushion_glute_flattening(
        skel,
        {pel_o.x, pel_o.y, pel_o.z},
        {lap_grid.h_right.x, lap_grid.h_right.y, lap_grid.h_right.z},
        {lap_grid.h_fwd.x, lap_grid.h_fwd.y, lap_grid.h_fwd.z},
        hs,
        ger_fair_40,
        seat_ctr_w,
        seat_y_lvl);
  }

  // Mode 7: Unified welded cross-seam C2 fairing + anti-self-fold dihedral unfolding across
  // Skin_IntegumentTorso & Skin_IntegumentLimbs (synced 1:1 to SAT, strictly age > 40y, 0.000 mm seam gap!)
  if (ger_fair_40 > 1e-3f && skin_tor && skin_lmb) {
    geriatric_ptosis_detail::WeldedFairRegionParams fcfg{};
    fcfg.age_weight_01 = ger_fair_40;
    fcfg.hs = hs;
    fcfg.is_seated = (seat_w > 0.5f);
    fcfg.is_female = is_female;
    fcfg.chest_origin = {frame.origin.x, frame.origin.y, frame.origin.z};
    fcfg.r_chest = {frame.r_chest.x, frame.r_chest.y, frame.r_chest.z};
    fcfg.u_chest = {frame.u_chest.x, frame.u_chest.y, frame.u_chest.z};
    fcfg.n_chest = {frame.n_chest.x, frame.n_chest.y, frame.n_chest.z};
    fcfg.y_origin_n = frame.y_origin_n;
    for (size_t si = 0u; si < 2u; ++si) {
      fcfg.arm_sh[si] = {arms[si].p_sh.x, arms[si].p_sh.y, arms[si].p_sh.z};
      fcfg.arm_axis[si] = {arms[si].axis.x, arms[si].axis.y, arms[si].axis.z};
      fcfg.arm_len[si] = arms[si].length_m;
      fcfg.arm_valid[si] = arms[si].valid;
      fcfg.knee_ctr[si] = {live_kn_ctr[si].x, live_kn_ctr[si].y, live_kn_ctr[si].z};
      fcfg.knee_valid[si] = live_has_kn[si];
    }
    fcfg.seat_ctr = seat_ctr_w;
    fcfg.seat_y = seat_y_lvl;
    fcfg.seat_fwd = {lap_grid.h_fwd.x, lap_grid.h_fwd.y, lap_grid.h_fwd.z};
    geriatric_ptosis_detail::apply_welded_geriatric_cross_seam_fairing(skel, fcfg);
  } else if (skin_tor && skin_lmb && skin_tor->normals.size() == skin_tor->positions.size() &&
             skin_lmb->normals.size() == skin_lmb->positions.size()) {
    // Re-unify strictly shared torso/limb boundary seam normals for midlife adults (25..40y)
    std::unordered_map<int64_t, V3> tor_map, shared_n;
    tor_map.reserve(skin_tor->positions.size() / 3u);
    for (size_t i = 0u; i < skin_tor->positions.size() / 3u; ++i) {
      const int64_t k = seam_quant_key(read_pos(*skin_tor, i));
      tor_map[k] = tor_map[k] + read_nrm(*skin_tor, i);
    }
    for (size_t i = 0u; i < skin_lmb->positions.size() / 3u; ++i) {
      const int64_t k = seam_quant_key(read_pos(*skin_lmb, i));
      if (const auto it = tor_map.find(k); it != tor_map.end()) {
        auto& dst = shared_n[k];
        if (len3(dst) < 1e-6f) dst = it->second;
        dst = dst + read_nrm(*skin_lmb, i);
      }
    }
    for (auto& kv : shared_n) kv.second = norm3(kv.second);
    auto apply_shared = [&](ProceduralBoneMesh& m) {
      for (size_t i = 0u; i < m.positions.size() / 3u; ++i) {
        if (const auto it = shared_n.find(seam_quant_key(read_pos(m, i))); it != shared_n.end()) {
          m.normals[i * 3u] = it->second.x; m.normals[i * 3u + 1u] = it->second.y; m.normals[i * 3u + 2u] = it->second.z;
        }
      }
    };
    if (!shared_n.empty()) { apply_shared(*skin_tor); apply_shared(*skin_lmb); }
  }

  // Strictly age > 40y cuff-locked Tutte anti-inversion unfolding on geriatric SAT shells (`inv == 0`)
  if (ger_fair_40 > 1e-3f) {
    auto unfold_sat = [](ProceduralBoneMesh* part) {
      if (!part) return;
      const size_t nv = part->positions.size() / 3u, nt = part->indices.size() / 3u;
      if (nv < 12u || nt < 12u) return;
      std::vector<std::vector<uint32_t>> adj;
      std::vector<float> seam_safe;
      build_adj_and_seam_safe(*part, adj, seam_safe);
      bool changed = false;
      for (int pass = 0; pass < 48; ++pass) {
        std::vector<V3> fn(nt), vn(nv, {0.0f, 0.0f, 0.0f});
        for (size_t t = 0u; t < nt; ++t) {
          const uint32_t a = part->indices[t * 3u], b = part->indices[t * 3u + 1u], c = part->indices[t * 3u + 2u];
          if (a >= nv || b >= nv || c >= nv) continue;
          const V3 f = cross3(read_pos(*part, b) - read_pos(*part, a), read_pos(*part, c) - read_pos(*part, a));
          fn[t] = f; vn[a] = vn[a] + f; vn[b] = vn[b] + f; vn[c] = vn[c] + f;
        }
        for (size_t i = 0u; i < nv; ++i) vn[i] = norm3(vn[i]);
        std::vector<uint8_t> bad(nv, 0u);
        bool any_bad = false;
        for (size_t t = 0u; t < nt; ++t) {
          const uint32_t a = part->indices[t * 3u], b = part->indices[t * 3u + 1u], c = part->indices[t * 3u + 2u];
          if (a >= nv || b >= nv || c >= nv || dot3(fn[t], fn[t]) <= 1e-24f) continue;
          if (dot3(fn[t], vn[a] + vn[b] + vn[c]) <= 0.0f) { bad[a] = bad[b] = bad[c] = 1u; any_bad = true; }
        }
        if (!any_bad) break;
        std::vector<uint8_t> dil = bad;
        for (int r = 0; r < 2; ++r) {
          auto nxt_d = dil;
          for (size_t i = 0u; i < nv; ++i) if (dil[i]) for (uint32_t nb : adj[i]) nxt_d[nb] = 1u;
          dil.swap(nxt_d);
        }
        std::vector<V3> nxt(nv);
        for (size_t i = 0u; i < nv; ++i) {
          const V3 p0 = read_pos(*part, i);
          nxt[i] = p0;
          if (!dil[i] || seam_safe[i] < 1e-4f || adj[i].empty()) continue;
          V3 avg{};
          for (uint32_t nb : adj[i]) avg = avg + read_pos(*part, nb);
          avg = avg * (1.0f / static_cast<float>(adj[i].size()));
          const V3 cand = p0 + (avg - p0) * (bad[i] ? 0.68f : 0.34f);
          if (is_finite_v3(cand)) { nxt[i] = cand; changed = true; }
        }
        for (size_t i = 0u; i < nv; ++i) write_pos(*part, i, nxt[i]);
      }
      if (changed) recompute_part_normals(*part);
    };
    unfold_sat(sat_tor);
    unfold_sat(sat_lmb);
  }

  rep.applied = (rep.breast_verts_deformed > 0u || rep.batwing_verts_deformed > 0u);
  return rep;
}

}  // namespace bs::anatomy
