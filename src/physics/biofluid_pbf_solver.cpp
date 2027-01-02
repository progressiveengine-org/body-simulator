// SPDX-License-Identifier: AGPL-3.0-only
#include "physics/biofluid_pbf_solver.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "core/parallel_for.h"

namespace bs::physics {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;
constexpr float kDeg2Rad = kPi / 180.0f;
constexpr float kGoldenAngleRad = 2.39996322972865332f;
constexpr uint32_t kPbfHashTableSize = 16384u;
constexpr uint32_t kPbfHashMask = kPbfHashTableSize - 1u;
constexpr float kPuddleAlpha = 0.75f;
constexpr float kAirRho = 1.225f;

struct V3 { float x = 0.0f, y = 0.0f, z = 0.0f; };
inline V3 to_v3(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }
inline std::array<float, 3> to_a3(const V3& v) noexcept { return {v.x, v.y, v.z}; }
inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline V3 neg3(const V3& v) noexcept { return {-v.x, -v.y, -v.z}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len2_3(const V3& a) noexcept { return std::max(0.0f, dot3(a, a)); }
inline float len3(const V3& a) noexcept { return std::sqrt(len2_3(a)); }
inline V3 safe_norm3(const V3& a, const V3& fb) noexcept {
  const float l = len3(a);
  if (l > 1e-7f && std::isfinite(l)) return a * (1.0f / l);
  const float lf = len3(fb);
  return (lf > 1e-7f && std::isfinite(lf)) ? (fb * (1.0f / lf)) : V3{0.0f, 1.0f, 0.0f};
}
inline float clampf(float v, float lo, float hi) noexcept { return std::clamp(v, lo, hi); }
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline bool is_fin3(const V3& v) noexcept { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
inline float sphere_vol(float r) noexcept { const float rc = std::max(0.0f, r); return (4.0f / 3.0f) * kPi * rc * rc * rc; }
inline float sphere_rad(float v) noexcept { return std::cbrt(std::max(0.0f, v) * 3.0f / (4.0f * kPi)); }

inline std::array<int32_t, 3> cell_coord(const V3& p, float ic) noexcept {
  return {static_cast<int32_t>(std::floor(p.x * ic)),
          static_cast<int32_t>(std::floor(p.y * ic)),
          static_cast<int32_t>(std::floor(p.z * ic))};
}
inline uint32_t hash_cell(int32_t x, int32_t y, int32_t z, uint32_t m) noexcept {
  return ((static_cast<uint32_t>(x) * 73856093u) ^ (static_cast<uint32_t>(y) * 19349663u) ^
          (static_cast<uint32_t>(z) * 83492791u)) & m;
}
inline void ortho_basis(const V3& ax, V3& t, V3& b) noexcept {
  const V3 h = (std::fabs(ax.y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  t = safe_norm3(cross3(h, ax), {1.0f, 0.0f, 0.0f});
  b = safe_norm3(cross3(ax, t), {0.0f, 0.0f, 1.0f});
}

V3 closest_pt_tri(const V3& p, const V3& a, const V3& b, const V3& c, std::array<float, 3>& bary) noexcept {
  const V3 ab = b - a, ac = c - a, ap = p - a;
  const float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) { bary = {1.0f, 0.0f, 0.0f}; return a; }
  const V3 bp = p - b; const float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) { bary = {0.0f, 1.0f, 0.0f}; return b; }
  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    const float v = d1 / std::max(1e-12f, d1 - d3); bary = {1.0f - v, v, 0.0f}; return a + ab * v;
  }
  const V3 cp = p - c; const float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) { bary = {0.0f, 0.0f, 1.0f}; return c; }
  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    const float w = d2 / std::max(1e-12f, d2 - d6); bary = {1.0f - w, 0.0f, w}; return a + ac * w;
  }
  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float w = (d4 - d3) / std::max(1e-12f, (d4 - d3) + (d5 - d6));
    bary = {0.0f, 1.0f - w, w}; return b + (c - b) * w;
  }
  const float inv = 1.0f / std::max(1e-12f, va + vb + vc), v = vb * inv, w = vc * inv;
  bary = {std::max(0.0f, 1.0f - v - w), std::max(0.0f, v), std::max(0.0f, w)};
  return a + ab * v + ac * w;
}

bool seg_hit_tri(const V3& p0, const V3& p1, const V3& a, const V3& b, const V3& c,
                 float& out_t, std::array<float, 3>& out_bary) noexcept {
  const V3 dir = p1 - p0, e1 = b - a, e2 = c - a, h = cross3(dir, e2);
  const float det = dot3(e1, h);
  if (std::fabs(det) < 1e-10f) return false;
  const float inv = 1.0f / det;
  const V3 s = p0 - a;
  const float u = inv * dot3(s, h);
  if (u < -1e-4f || u > 1.0001f) return false;
  const V3 q = cross3(s, e1);
  const float v = inv * dot3(dir, q);
  if (v < -1e-4f || (u + v) > 1.0001f) return false;
  const float t = inv * dot3(e2, q);
  if (t < 0.0f || t > 1.0f) return false;
  const float uc = clamp01(u), vc = clamp01(v), wc = std::max(0.0f, 1.0f - uc - vc);
  const float ns = std::max(1e-8f, uc + vc + wc);
  out_t = t; out_bary = {wc / ns, uc / ns, vc / ns};
  return true;
}

inline float poly6_w(float r2, float h2, float c) noexcept {
  if (r2 >= h2) return 0.0f;
  const float d = h2 - r2; return c * d * d * d;
}
inline V3 spiky_grad(const V3& rv, float r, float h, float c) noexcept {
  if (r <= 1e-7f || r >= h) return {0.0f, 0.0f, 0.0f};
  const float d = h - r; return rv * ((c * d * d) / r);
}
inline float akinci_cohesion_w(float r, float h) noexcept {
  const float u = r / std::max(h, 1e-6f);
  if (u <= 0.0f || u >= 1.0f) return 0.0f;
  const float q = (1.0f - u) * u, q3 = q * q * q;
  return (u > 0.5f) ? q3 : (2.0f * q3 - (1.0f / 64.0f));
}
inline float eff_wetting_cos_theta(const BioFluidRheology& r, float w) noexcept {
  const float cw = clamp01(w);
  return clampf(std::cos(clampf(r.contact_angle_deg, 5.0f, 165.0f) * kDeg2Rad) * (0.45f + 0.85f * cw) - 0.25f * (1.0f - cw), -0.85f, 0.96f);
}
inline float cap_pin_h(const BioFluidRheology& r, float w) noexcept {
  const float sth = std::sin(clampf(r.contact_angle_deg, 5.0f, 165.0f) * kDeg2Rad);
  return 0.000036f * (0.60f + 0.90f * sth) * (0.45f + 0.75f * clamp01(w)) *
         std::sqrt(std::max(r.surface_tension_n_m, 0.01f) / 0.072f);
}
inline float cap_ret_h(const BioFluidRheology& r, float w) noexcept {
  return 0.0024f * (0.35f + 1.15f * clamp01(w)) *
         clampf(std::sqrt(std::max(r.surface_tension_n_m, 0.01f) / 0.072f), 0.5f, 1.8f);
}
inline float puddle_eq_h(const BioFluidRheology& r, float g) noexcept {
  const float lc = std::sqrt(std::max(r.surface_tension_n_m, 0.005f) /
                             (std::max(r.rest_density_kg_m3, 100.0f) * std::max(g, 0.1f)));
  return clampf(2.0f * lc * std::sin(0.5f * clampf(r.contact_angle_deg, 8.0f, 150.0f) * kDeg2Rad), 0.0005f, 0.0045f);
}
inline float vis_wet(float h) noexcept { return clamp01(h / 0.00035f); }

inline void add_surf_vol(SurfaceWetnessField& f, size_t vi, float dv, uint32_t sp) noexcept {
  if (dv > 0.0f && (f.species_id[vi] == 0u || dv >= f.volume_m3[vi] * 0.5f)) f.species_id[vi] = sp;
  f.volume_m3[vi] = std::max(0.0f, f.volume_m3[vi] + dv);
  f.thickness_m[vi] = f.volume_m3[vi] / f.vertex_area_m2[vi];
  f.wetness_01[vi] = vis_wet(f.thickness_m[vi]);
  if (f.volume_m3[vi] <= 1e-15f) f.species_id[vi] = 0u;
}

inline BioFluidParticle make_p_rec(const V3& pos, const V3& vel, float vol,
                                   const BioFluidRheology& r, uint32_t sp) noexcept {
  BioFluidParticle p{};
  p.position = to_a3(pos); p.velocity = to_a3(vel); p.volume_m3 = vol;
  p.mass_kg = vol * r.rest_density_kg_m3;
  p.radius_m = clampf(sphere_rad(vol), 0.0003f, 0.015f);
  p.density_kg_m3 = r.rest_density_kg_m3; p.effective_viscosity_pa_s = r.viscosity_zero_pa_s;
  p.species_id = sp; p.active = true;
  return p;
}

template <typename AccelT, typename Fn>
inline void for_each_tri_box(const AccelT& ac, const V3& qmin, const V3& qmax, Fn&& fn) {
  for (uint32_t lt : ac.large_tris) fn(lt);
  const float ic = 1.0f / ac.tri_cell_size;
  const auto c0 = cell_coord(qmin, ic), c1 = cell_coord(qmax, ic);
  const uint32_t m = ac.tri_table_size - 1u;
  for (int32_t x = c0[0]; x <= c1[0]; ++x)
    for (int32_t y = c0[1]; y <= c1[1]; ++y)
      for (int32_t z = c0[2]; z <= c1[2]; ++z) {
        const uint32_t hk = hash_cell(x, y, z, m);
        for (uint32_t s = ac.tri_cell_start[hk]; s < ac.tri_cell_end[hk]; ++s) {
          const auto& cc = ac.tri_cell_coords[s];
          if (cc[0] == x && cc[1] == y && cc[2] == z) fn(ac.tri_sorted_ids[s]);
        }
      }
}

struct ParticleSurfaceHit {
  bool hit = false; size_t surface_idx = 0u; uint32_t tri_idx = 0u;
  V3 closest_pt{}; V3 normal{}; std::array<float, 3> bary{1.0f, 0.0f, 0.0f};
};

inline void put_vtx(BioFluidRenderMesh& out, uint32_t& vc, const V3& pos, const V3& nrm, const V3& fb,
                    float u, float v, uint32_t sp, float th, BioFluidMeshElementKind k) noexcept {
  out.positions[vc] = to_a3(pos); out.normals[vc] = to_a3(safe_norm3(nrm, fb)); out.uvs[vc] = {u, v};
  out.vertex_species_id[vc] = sp; out.vertex_thickness_m[vc] = th;
  out.vertex_element_kind[vc] = static_cast<uint8_t>(k); ++vc;
}
inline void put_tri(BioFluidRenderMesh& out, uint32_t& ic, uint32_t a, uint32_t b, uint32_t c) noexcept {
  out.indices[ic++] = a; out.indices[ic++] = b; out.indices[ic++] = c;
}
inline void put_fan(BioFluidRenderMesh& out, uint32_t& ic, uint32_t pole, uint32_t ring,
                    uint32_t segs, bool flip) noexcept {
  for (uint32_t s = 0u; s < segs; ++s) {
    const uint32_t s1 = (s + 1u) % segs;
    if (!flip) put_tri(out, ic, pole, ring + s, ring + s1);
    else put_tri(out, ic, pole, ring + s1, ring + s);
  }
}
inline void put_quads(BioFluidRenderMesh& out, uint32_t& ic, uint32_t r0, uint32_t r1,
                      uint32_t segs, bool flip) noexcept {
  for (uint32_t s = 0u; s < segs; ++s) {
    const uint32_t s1 = (s + 1u) % segs;
    if (!flip) { put_tri(out, ic, r0 + s, r1 + s, r1 + s1); put_tri(out, ic, r0 + s, r1 + s1, r0 + s1); }
    else { put_tri(out, ic, r0 + s, r0 + s1, r1 + s1); put_tri(out, ic, r0 + s, r1 + s1, r1 + s); }
  }
}

}  // namespace

BioFluidRheology make_biofluid_rheology(BioFluidPreset preset) noexcept {
  static constexpr BioFluidRheology kPresets[6] = {
      {1u, 998.0f, 0.0010f, 0.0010f, 0.000f, 1.0000f, 2.0f, 0.072f, 0.000f, 0.000f, 38.0f, 1.5e-7f, 0.020f},
      {2u, 1025.0f, 0.0018f, 0.0014f, 0.050f, 0.9200f, 2.0f, 0.058f, 0.002f, 0.004f, 34.0f, 1.0e-7f, 0.015f},
      {3u, 1060.0f, 0.0560f, 0.00345f, 3.313f, 0.3568f, 2.0f, 0.056f, 0.015f, 0.015f, 42.0f, 6.0e-8f, 0.010f},
      {4u, 1012.0f, 0.0850f, 0.0045f, 0.850f, 0.4800f, 2.0f, 0.052f, 0.140f, 0.075f, 28.0f, 4.0e-8f, 0.006f},
      {5u, 1018.0f, 0.6500f, 0.0150f, 2.400f, 0.3200f, 2.0f, 0.048f, 0.420f, 0.140f, 25.0f, 2.0e-8f, 0.003f},
      {6u, 1045.0f, 3.2000f, 0.0800f, 4.500f, 0.2800f, 2.0f, 0.044f, 0.280f, 0.090f, 52.0f, 1.0e-8f, 0.001f},
  };
  const uint32_t i = static_cast<uint32_t>(preset);
  return (i >= 1u && i <= 6u) ? kPresets[i - 1u] : kPresets[0];
}

float evaluate_carreau_yasuda_viscosity(const BioFluidRheology& r, float shear_rate_inv_s) noexcept {
  const float mu0 = clampf(r.viscosity_zero_pa_s, 1e-5f, 1e3f);
  const float mu_inf = clampf(r.viscosity_inf_pa_s, 1e-5f, mu0);
  const float lam = std::max(0.0f, r.carreau_lambda_s), gd = std::max(0.0f, shear_rate_inv_s);
  if (lam <= 1e-8f || std::fabs(mu0 - mu_inf) <= 1e-8f || gd <= 1e-8f) return mu0;
  const float a = std::max(0.2f, r.carreau_yasuda_a), n = clampf(r.carreau_power_n, 0.05f, 1.5f);
  const float mu = mu_inf + (mu0 - mu_inf) * std::pow(1.0f + std::pow(lam * gd, a), (n - 1.0f) / a);
  return std::isfinite(mu) ? clampf(mu, 1e-5f, 1e3f) : mu0;
}

template <typename RangeFn>
void BioFluidSolver::run_parallel_range(size_t b, size_t e, RangeFn&& fn, size_t min_chunk) const {
  if (e <= b) return;
  if (thread_count_ == 1u || (e - b) <= min_chunk) { fn(b, e); return; }
  bs::parallel_for_range(b, e, std::forward<RangeFn>(fn), min_chunk);
}

BioFluidSolver::BioFluidSolver(const BioFluidSolverConfig& config)
    : config_(config), fallback_rheology_(make_aqueous_rheology()) {
  for (uint32_t id = 1u; id <= 6u; ++id) register_rheology(make_biofluid_rheology(static_cast<BioFluidPreset>(id)));
  pbf_cell_start_.resize(kPbfHashTableSize, 0u);
  pbf_cell_end_.resize(kPbfHashTableSize, 0u);
  pbf_cell_counts_.resize(kPbfHashTableSize, 0u);
}

void BioFluidSolver::register_rheology(const BioFluidRheology& rheology) {
  for (auto& ex : rheologies_) if (ex.species_id == rheology.species_id) { ex = rheology; return; }
  rheologies_.push_back(rheology);
}

const BioFluidRheology& BioFluidSolver::get_rheology(uint32_t species_id) const noexcept {
  for (const auto& r : rheologies_) if (r.species_id == species_id) return r;
  return fallback_rheology_;
}

void BioFluidSolver::reset_fluid_state() {
  sim_time_s_ = 0.0;
  particles_.clear(); puddles_.clear(); filaments_.clear(); pair_contacts_.clear();
  for (auto& f : surface_fields_) {
    std::fill(f.volume_m3.begin(), f.volume_m3.end(), 0.0f);
    std::fill(f.thickness_m.begin(), f.thickness_m.end(), 0.0f);
    std::fill(f.wetness_01.begin(), f.wetness_01.end(), 0.0f);
    std::fill(f.species_id.begin(), f.species_id.end(), 0u);
    std::fill(f.rivulet_velocity.begin(), f.rivulet_velocity.end(), std::array<float, 3>{0.0f, 0.0f, 0.0f});
    std::fill(f.detach_cooldown_s.begin(), f.detach_cooldown_s.end(), 0.0f);
  }
  for (auto& e : emitters_) { e.accumulated_volume_m3 = 0.0f; e.spawn_counter = 0u; }
  for (auto& pr : probes_) {
    pr.carried_volume_m3 = 0.0f; pr.species_id = 0u; pr.in_contact = false;
    pr.last_contact_surface_id = -1; pr.last_contact_vertex = 0u; pr.last_contact_species_id = 0u;
  }
  total_injected_volume_m3_ = total_evaporated_volume_m3_ = total_absorbed_volume_m3_ = 0.0;
  total_overhang_drops_ = total_filaments_spawned_ = total_filaments_snapped_ = 0u;
}

int32_t BioFluidSolver::find_surface_index(uint32_t sid) const noexcept {
  for (size_t i = 0u; i < surfaces_.size(); ++i) if (surfaces_[i].surface_id == sid) return static_cast<int32_t>(i);
  return -1;
}
int32_t BioFluidSolver::find_probe_index(uint32_t pid) const noexcept {
  for (size_t i = 0u; i < probes_.size(); ++i) if (probes_[i].probe_id == pid) return static_cast<int32_t>(i);
  return -1;
}
const SurfaceWetnessField* BioFluidSolver::find_surface_field(uint32_t sid) const noexcept {
  const int32_t i = find_surface_index(sid); return (i >= 0) ? &surface_fields_[static_cast<size_t>(i)] : nullptr;
}
const BioFluidContactProbe* BioFluidSolver::find_contact_probe(uint32_t pid) const noexcept {
  const int32_t i = find_probe_index(pid); return (i >= 0) ? &probes_[static_cast<size_t>(i)] : nullptr;
}

size_t BioFluidSolver::add_surface_mesh(BioFluidSurfaceMesh mesh) {
  const size_t nv = mesh.positions.size();
  mesh.wettability_01 = clamp01(mesh.wettability_01);
  mesh.porosity_01 = clamp01(mesh.porosity_01);
  if (mesh.velocities.size() != nv) mesh.velocities.assign(nv, {0.0f, 0.0f, 0.0f});
  SurfaceWetnessField field{};
  field.surface_id = mesh.surface_id;
  field.vertex_area_m2.assign(nv, 1e-6f); field.volume_m3.assign(nv, 0.0f);
  field.thickness_m.assign(nv, 0.0f); field.wetness_01.assign(nv, 0.0f);
  field.species_id.assign(nv, 0u); field.rivulet_velocity.assign(nv, {0.0f, 0.0f, 0.0f});
  field.detach_cooldown_s.assign(nv, 0.0f);
  const size_t idx = surfaces_.size();
  surfaces_.push_back(std::move(mesh));
  surface_fields_.push_back(std::move(field));
  surface_accels_.emplace_back();
  rebuild_surface_topology(idx);
  rebuild_surface_tri_grid(idx);
  return idx;
}

void BioFluidSolver::rebuild_surface_topology(size_t s_idx) {
  auto& mesh = surfaces_[s_idx]; auto& field = surface_fields_[s_idx]; auto& ac = surface_accels_[s_idx];
  const size_t nv = mesh.positions.size(), nt = mesh.indices.size() / 3u;
  const bool need_n = (mesh.normals.size() != nv);
  std::vector<V3> nacc(nv, {0.0f, 0.0f, 0.0f});
  std::fill(field.vertex_area_m2.begin(), field.vertex_area_m2.end(), 0.0f);
  ac.tri_normals.assign(nt, {0.0f, 1.0f, 0.0f});
  std::vector<uint64_t> edges; edges.reserve(nt * 6u);

  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t i0 = mesh.indices[t * 3u], i1 = mesh.indices[t * 3u + 1u], i2 = mesh.indices[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const V3 cr = cross3(to_v3(mesh.positions[i1]) - to_v3(mesh.positions[i0]),
                         to_v3(mesh.positions[i2]) - to_v3(mesh.positions[i0]));
    const float cl = len3(cr), ta = (0.5f * cl) / 3.0f;
    ac.tri_normals[t] = to_a3((cl > 1e-10f) ? (cr * (1.0f / cl)) : V3{0.0f, 1.0f, 0.0f});
    field.vertex_area_m2[i0] += ta; field.vertex_area_m2[i1] += ta; field.vertex_area_m2[i2] += ta;
    if (need_n) { nacc[i0] = nacc[i0] + cr; nacc[i1] = nacc[i1] + cr; nacc[i2] = nacc[i2] + cr; }
    auto pe = [&](uint32_t u, uint32_t v) {
      if (u != v) { edges.push_back((static_cast<uint64_t>(u) << 32u) | v); edges.push_back((static_cast<uint64_t>(v) << 32u) | u); }
    };
    pe(i0, i1); pe(i1, i2); pe(i2, i0);
  }
  if (need_n) mesh.normals.resize(nv);
  for (size_t i = 0u; i < nv; ++i) {
    mesh.normals[i] = to_a3(safe_norm3(need_n ? nacc[i] : to_v3(mesh.normals[i]), {0.0f, 1.0f, 0.0f}));
    field.vertex_area_m2[i] = std::max(field.vertex_area_m2[i], 1e-8f);
  }

  std::sort(edges.begin(), edges.end());
  edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
  ac.adj_offsets.assign(nv + 1u, 0u);
  for (uint64_t k : edges) ac.adj_offsets[static_cast<uint32_t>(k >> 32u) + 1u] += 1u;
  for (size_t i = 0u; i < nv; ++i) ac.adj_offsets[i + 1u] += ac.adj_offsets[i];

  const size_t ne = edges.size();
  ac.adj_neighbors.resize(ne); ac.adj_rev_slot.assign(ne, 0u);
  ac.adj_edge_len.resize(ne); ac.adj_edge_width.resize(ne);
  std::vector<uint32_t> wp = ac.adj_offsets;
  for (uint64_t k : edges) {
    const uint32_t u = static_cast<uint32_t>(k >> 32u), v = static_cast<uint32_t>(k & 0xFFFFFFFFu), sl = wp[u]++;
    ac.adj_neighbors[sl] = v;
    const float d = std::max(1e-5f, len3(to_v3(mesh.positions[v]) - to_v3(mesh.positions[u])));
    ac.adj_edge_len[sl] = d;
    ac.adj_edge_width[sl] = clampf(0.5f * (field.vertex_area_m2[u] + field.vertex_area_m2[v]) / d, 1e-4f, d * 1.5f);
  }
  for (uint32_t u = 0u; u < static_cast<uint32_t>(nv); ++u)
    for (uint32_t sl = ac.adj_offsets[u]; sl < ac.adj_offsets[u + 1u]; ++sl) {
      const uint32_t v = ac.adj_neighbors[sl];
      auto it = std::lower_bound(ac.adj_neighbors.begin() + static_cast<ptrdiff_t>(ac.adj_offsets[v]),
                                 ac.adj_neighbors.begin() + static_cast<ptrdiff_t>(ac.adj_offsets[v + 1u]), u);
      ac.adj_rev_slot[sl] = static_cast<uint32_t>(std::distance(ac.adj_neighbors.begin(), it));
    }
}

void BioFluidSolver::rebuild_surface_tri_grid(size_t s_idx) {
  const auto& mesh = surfaces_[s_idx]; auto& ac = surface_accels_[s_idx];
  const size_t nv = mesh.positions.size(), nt = mesh.indices.size() / 3u;
  ac.large_tris.clear(); ac.tri_sorted_ids.clear(); ac.tri_cell_coords.clear();
  if (nv == 0u || nt == 0u) {
    ac.aabb_min = ac.aabb_max = {0.0f, 0.0f, 0.0f};
    ac.tri_cell_start.assign(ac.tri_table_size, 0u); ac.tri_cell_end.assign(ac.tri_table_size, 0u); return;
  }
  V3 bmin = to_v3(mesh.positions[0]), bmax = bmin;
  for (size_t i = 1u; i < nv; ++i) {
    const V3 p = to_v3(mesh.positions[i]);
    bmin = {std::min(bmin.x, p.x), std::min(bmin.y, p.y), std::min(bmin.z, p.z)};
    bmax = {std::max(bmax.x, p.x), std::max(bmax.y, p.y), std::max(bmax.z, p.z)};
  }
  ac.aabb_min = to_a3(bmin); ac.aabb_max = to_a3(bmax);

  double sum_e = 0.0; size_t val = 0u;
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t i0 = mesh.indices[t * 3u], i1 = mesh.indices[t * 3u + 1u], i2 = mesh.indices[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const V3 p0 = to_v3(mesh.positions[i0]), p1 = to_v3(mesh.positions[i1]), p2 = to_v3(mesh.positions[i2]);
    sum_e += std::max({std::max({p0.x, p1.x, p2.x}) - std::min({p0.x, p1.x, p2.x}),
                       std::max({p0.y, p1.y, p2.y}) - std::min({p0.y, p1.y, p2.y}),
                       std::max({p0.z, p1.z, p2.z}) - std::min({p0.z, p1.z, p2.z})});
    ++val;
  }
  ac.tri_cell_size = clampf(std::max((val > 0u ? static_cast<float>(sum_e / val) : 0.02f) * 1.5f,
                                     config_.smoothing_radius_m * 1.5f), 0.008f, 0.15f);
  const float ic = 1.0f / ac.tri_cell_size;
  const uint32_t tsz = ac.tri_table_size, mask = tsz - 1u;

  struct Ref { uint32_t h, tid; std::array<int32_t, 3> cc; };
  std::vector<Ref> refs; refs.reserve(nt * 2u);
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t i0 = mesh.indices[t * 3u], i1 = mesh.indices[t * 3u + 1u], i2 = mesh.indices[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const V3 p0 = to_v3(mesh.positions[i0]), p1 = to_v3(mesh.positions[i1]), p2 = to_v3(mesh.positions[i2]);
    const auto c0 = cell_coord({std::min({p0.x, p1.x, p2.x}), std::min({p0.y, p1.y, p2.y}), std::min({p0.z, p1.z, p2.z})}, ic);
    const auto c1 = cell_coord({std::max({p0.x, p1.x, p2.x}), std::max({p0.y, p1.y, p2.y}), std::max({p0.z, p1.z, p2.z})}, ic);
    if ((static_cast<int64_t>(c1[0]) - c0[0] + 1) * (static_cast<int64_t>(c1[1]) - c0[1] + 1) *
            (static_cast<int64_t>(c1[2]) - c0[2] + 1) > 64) { ac.large_tris.push_back(static_cast<uint32_t>(t)); continue; }
    for (int32_t x = c0[0]; x <= c1[0]; ++x)
      for (int32_t y = c0[1]; y <= c1[1]; ++y)
        for (int32_t z = c0[2]; z <= c1[2]; ++z)
          refs.push_back({hash_cell(x, y, z, mask), static_cast<uint32_t>(t), {x, y, z}});
  }
  std::vector<uint32_t> cnt(tsz, 0u);
  for (const auto& r : refs) cnt[r.h] += 1u;
  ac.tri_cell_start.assign(tsz, 0u); ac.tri_cell_end.assign(tsz, 0u);
  uint32_t run = 0u;
  for (uint32_t h = 0u; h < tsz; ++h) { ac.tri_cell_start[h] = run; run += cnt[h]; ac.tri_cell_end[h] = run; }
  ac.tri_sorted_ids.resize(refs.size()); ac.tri_cell_coords.resize(refs.size());
  std::vector<uint32_t> cur = ac.tri_cell_start;
  for (const auto& r : refs) { const uint32_t p = cur[r.h]++; ac.tri_sorted_ids[p] = r.tid; ac.tri_cell_coords[p] = r.cc; }
}

bool BioFluidSolver::update_surface_mesh_positions(
    uint32_t surface_id, const std::vector<std::array<float, 3>>& new_positions, float dt_s) {
  const int32_t idx = find_surface_index(surface_id);
  if (idx < 0 || new_positions.size() != surfaces_[static_cast<size_t>(idx)].positions.size()) return false;
  auto& mesh = surfaces_[static_cast<size_t>(idx)]; auto& ac = surface_accels_[static_cast<size_t>(idx)];
  const size_t nv = mesh.positions.size(), nt = mesh.indices.size() / 3u;
  const float inv_dt = (dt_s > 1e-6f) ? (1.0f / dt_s) : 0.0f;
  for (size_t i = 0u; i < nv; ++i) {
    mesh.velocities[i] = (inv_dt > 0.0f) ? to_a3((to_v3(new_positions[i]) - to_v3(mesh.positions[i])) * inv_dt)
                                         : std::array<float, 3>{0.0f, 0.0f, 0.0f};
    mesh.positions[i] = new_positions[i];
  }
  std::vector<V3> nacc(nv, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t i0 = mesh.indices[t * 3u], i1 = mesh.indices[t * 3u + 1u], i2 = mesh.indices[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const V3 cr = cross3(to_v3(mesh.positions[i1]) - to_v3(mesh.positions[i0]),
                         to_v3(mesh.positions[i2]) - to_v3(mesh.positions[i0]));
    ac.tri_normals[t] = to_a3(safe_norm3(cr, {0.0f, 1.0f, 0.0f}));
    nacc[i0] = nacc[i0] + cr; nacc[i1] = nacc[i1] + cr; nacc[i2] = nacc[i2] + cr;
  }
  for (size_t i = 0u; i < nv; ++i) mesh.normals[i] = to_a3(safe_norm3(nacc[i], {0.0f, 1.0f, 0.0f}));
  for (size_t u = 0u; u < nv; ++u)
    for (uint32_t s = ac.adj_offsets[u]; s < ac.adj_offsets[u + 1u]; ++s)
      ac.adj_edge_len[s] = std::max(1e-5f, len3(to_v3(mesh.positions[ac.adj_neighbors[s]]) - to_v3(mesh.positions[u])));
  rebuild_surface_tri_grid(static_cast<size_t>(idx));
  return true;
}

bool BioFluidSolver::deposit_surface_film(
    uint32_t surface_id, const std::array<float, 3>& center, float radius_m, float volume_m3, uint32_t species_id) {
  const int32_t idx = find_surface_index(surface_id);
  if (idx < 0 || volume_m3 <= 0.0f) return false;
  const auto& mesh = surfaces_[static_cast<size_t>(idx)];
  auto& field = surface_fields_[static_cast<size_t>(idx)];
  if (mesh.positions.empty()) return false;
  const V3 c = to_v3(center); const float rad = std::max(radius_m, 1e-4f);
  std::vector<size_t> hits; std::vector<float> ws;
  float wsum = 0.0f, best_d2 = std::numeric_limits<float>::max(); size_t best_v = 0u;
  for (size_t i = 0u; i < mesh.positions.size(); ++i) {
    const float d2 = len2_3(to_v3(mesh.positions[i]) - c);
    if (d2 < best_d2) { best_d2 = d2; best_v = i; }
    if (d2 <= rad * rad) { const float w = std::max(0.05f, 1.0f - std::sqrt(d2) / rad); hits.push_back(i); ws.push_back(w); wsum += w; }
  }
  if (hits.empty()) { hits.push_back(best_v); ws.push_back(1.0f); wsum = 1.0f; }
  double dep = 0.0;
  for (size_t k = 0u; k < hits.size(); ++k) {
    const float dv = volume_m3 * (ws[k] / wsum);
    add_surf_vol(field, hits[k], dv, species_id); dep += static_cast<double>(dv);
  }
  total_injected_volume_m3_ += dep;
  return true;
}

bool BioFluidSolver::deposit_surface_vertex_volume(
    uint32_t surface_id, uint32_t vertex_idx, float volume_m3, uint32_t species_id) {
  const int32_t idx = find_surface_index(surface_id);
  if (idx < 0 || volume_m3 <= 0.0f || vertex_idx >= surface_fields_[static_cast<size_t>(idx)].volume_m3.size()) return false;
  add_surf_vol(surface_fields_[static_cast<size_t>(idx)], vertex_idx, volume_m3, species_id);
  total_injected_volume_m3_ += static_cast<double>(volume_m3);
  return true;
}

uint32_t BioFluidSolver::add_emitter(BioFluidEmitter emitter) {
  emitter.emitter_id = (emitter.emitter_id == 0u) ? next_emitter_id_++ : emitter.emitter_id;
  next_emitter_id_ = std::max(next_emitter_id_, emitter.emitter_id + 1u);
  emitter.direction = to_a3(safe_norm3(to_v3(emitter.direction), {0.0f, -1.0f, 0.0f}));
  emitters_.push_back(emitter);
  return emitter.emitter_id;
}
bool BioFluidSolver::set_emitter_active(uint32_t id, bool active) noexcept {
  for (auto& e : emitters_) {
    if (e.emitter_id == id) { e.active = active; return true; }
  }
  return false;
}
bool BioFluidSolver::set_emitter_pose(uint32_t id, const std::array<float, 3>& p, const std::array<float, 3>& d) noexcept {
  for (auto& e : emitters_) if (e.emitter_id == id) {
    e.position = p; e.direction = to_a3(safe_norm3(to_v3(d), {0.0f, -1.0f, 0.0f})); return true;
  }
  return false;
}
size_t BioFluidSolver::add_particle(const std::array<float, 3>& pos, const std::array<float, 3>& vel,
                                    float volume_m3, uint32_t species_id) {
  const float vol = std::max(volume_m3, 1e-11f);
  particles_.push_back(make_p_rec(to_v3(pos), to_v3(vel), vol, get_rheology(species_id), species_id));
  total_injected_volume_m3_ += static_cast<double>(vol);
  return particles_.size() - 1u;
}
uint32_t BioFluidSolver::add_contact_probe(BioFluidContactProbe probe) {
  probe.probe_id = (probe.probe_id == 0u) ? next_probe_id_++ : probe.probe_id;
  next_probe_id_ = std::max(next_probe_id_, probe.probe_id + 1u);
  probe.wettability_01 = clamp01(probe.wettability_01); probe.radius_m = std::max(probe.radius_m, 0.001f);
  probe.prev_position = probe.position;
  if (probe.carried_volume_m3 > 0.0f) total_injected_volume_m3_ += static_cast<double>(probe.carried_volume_m3);
  probes_.push_back(probe);
  return probe.probe_id;
}
bool BioFluidSolver::set_contact_probe_pose(uint32_t id, const std::array<float, 3>& p) noexcept {
  const int32_t i = find_probe_index(id); if (i < 0) return false;
  probes_[static_cast<size_t>(i)].position = p; return true;
}
bool BioFluidSolver::set_contact_probe_active(uint32_t id, bool active) noexcept {
  const int32_t i = find_probe_index(id); if (i < 0) return false;
  probes_[static_cast<size_t>(i)].active = active; return true;
}

uint32_t BioFluidSolver::create_filament_internal(
    FilamentAnchorKind ka, uint32_t ida, uint32_t va, const std::array<float, 3>& pa_a,
    FilamentAnchorKind kb, uint32_t idb, uint32_t vb, const std::array<float, 3>& pb_a,
    float volume_m3, uint32_t species_id) {
  const auto& r = get_rheology(species_id);
  if (!config_.enable_filaments || volume_m3 <= 1e-11f ||
      r.extensional_relaxation_s <= 1e-4f || r.max_filament_length_m <= 1e-3f) return 0u;
  BioFluidFilament f{};
  f.filament_id = next_filament_id_++; f.species_id = species_id;
  f.anchor_a_kind = ka; f.anchor_a_id = ida; f.anchor_a_vertex = va; f.anchor_a_pos = pa_a;
  f.anchor_b_kind = kb; f.anchor_b_id = idb; f.anchor_b_vertex = vb; f.anchor_b_pos = pb_a;
  f.volume_m3 = volume_m3; f.relaxation_s = r.extensional_relaxation_s; f.max_length_m = r.max_filament_length_m;
  const V3 pa = to_v3(pa_a), pb = to_v3(pb_a);
  f.initial_length_m = f.current_length_m = std::max(0.002f, len3(pb - pa));
  f.initial_mid_radius_m = f.mid_radius_m = clampf(std::sqrt(volume_m3 / (kPi * f.initial_length_m)), 0.00025f, 0.005f);
  const size_t nn = std::max<size_t>(5u, config_.filament_node_count);
  f.nodes.resize(nn); f.node_velocities.assign(nn, {0.0f, 0.0f, 0.0f}); f.node_radii_m.assign(nn, f.mid_radius_m);
  for (size_t k = 0u; k < nn; ++k) f.nodes[k] = to_a3(pa + (pb - pa) * (static_cast<float>(k) / static_cast<float>(nn - 1u)));
  filaments_.push_back(std::move(f));
  ++total_filaments_spawned_;
  return filaments_.back().filament_id;
}

uint32_t BioFluidSolver::spawn_surface_filament(
    uint32_t sa_id, uint32_t va, uint32_t sb_id, uint32_t vb, float volume_m3, uint32_t species_id) {
  const int32_t sa = find_surface_index(sa_id), sb = find_surface_index(sb_id);
  if (sa < 0 || sb < 0) return 0u;
  const auto& ma = surfaces_[static_cast<size_t>(sa)]; const auto& mb = surfaces_[static_cast<size_t>(sb)];
  if (va >= ma.positions.size() || vb >= mb.positions.size()) return 0u;
  const uint32_t fid = create_filament_internal(FilamentAnchorKind::SurfaceVertex, sa_id, va, ma.positions[va],
      FilamentAnchorKind::SurfaceVertex, sb_id, vb, mb.positions[vb], volume_m3, species_id);
  if (fid != 0u) total_injected_volume_m3_ += static_cast<double>(volume_m3);
  return fid;
}

void BioFluidSolver::step(float dt_s) {
  if (!(dt_s > 0.0f) || !std::isfinite(dt_s)) return;
  const int n_sub = std::max(1, static_cast<int>(std::ceil(dt_s / std::max(1e-4f, config_.max_substep_dt_s))));
  const float sub_dt = dt_s / static_cast<float>(n_sub);
  std::vector<V3> p0(probes_.size()), p1(probes_.size());
  for (size_t i = 0u; i < probes_.size(); ++i) {
    p0[i] = to_v3(probes_[i].prev_position); p1[i] = to_v3(probes_[i].position);
    probes_[i].velocity = to_a3((p1[i] - p0[i]) * (1.0f / dt_s));
  }
  for (int s = 0; s < n_sub; ++s) {
    const float f = static_cast<float>(s + 1) / static_cast<float>(n_sub);
    for (size_t i = 0u; i < probes_.size(); ++i) probes_[i].position = to_a3(p0[i] + (p1[i] - p0[i]) * f);
    substep(sub_dt);
  }
  for (size_t i = 0u; i < probes_.size(); ++i) { probes_[i].position = to_a3(p1[i]); probes_[i].prev_position = probes_[i].position; }
}

void BioFluidSolver::substep(float dt) {
  step_emitters(dt); step_pbf_particles(dt); resolve_particle_collisions(dt);
  step_surface_films(dt); step_overhang_detachment(dt); step_floor_puddles(dt);
  step_contact_probes(dt); step_surface_pair_bridging(); step_filaments(dt);
  std::erase_if(particles_, [](const BioFluidParticle& p) { return !p.active; });
  std::erase_if(filaments_, [](const BioFluidFilament& f) { return !f.active; });
  std::erase_if(puddles_, [](const FloorPuddle& pd) { return !pd.active || pd.volume_m3 <= 1e-14f; });
  sim_time_s_ += static_cast<double>(dt);
}

void BioFluidSolver::step_emitters(float dt) {
  const float tv = sphere_vol(config_.particle_radius_m);
  if (tv <= 1e-12f) return;
  for (auto& em : emitters_) {
    if (!em.active || em.flow_rate_ml_s <= 0.0f) continue;
    em.accumulated_volume_m3 += em.flow_rate_ml_s * 1e-6f * dt;
    const V3 dir = safe_norm3(to_v3(em.direction), {0.0f, -1.0f, 0.0f});
    V3 tu{}, tv_a{}; ortho_basis(dir, tu, tv_a);
    const auto& rheo = get_rheology(em.species_id);
    while (em.accumulated_volume_m3 >= tv && particles_.size() < config_.max_particles) {
      em.accumulated_volume_m3 -= tv;
      const uint32_t seq = em.spawn_counter++;
      const float ang = static_cast<float>(seq) * kGoldenAngleRad;
      const float ro = em.radius_m * 0.75f * std::sqrt(static_cast<float>((seq % 17u) + 1u) / 18.0f);
      auto p = make_p_rec(to_v3(em.position) + (tu * std::cos(ang) + tv_a * std::sin(ang)) * ro,
                          dir * em.initial_speed_m_s, tv, rheo, em.species_id);
      p.radius_m = config_.particle_radius_m;
      particles_.push_back(p);
      total_injected_volume_m3_ += static_cast<double>(tv);
    }
  }
}

void BioFluidSolver::step_pbf_particles(float dt) {
  const size_t n = particles_.size();
  if (n == 0u) return;
  const V3 grav = to_v3(config_.gravity_m_s2);
  const float h = std::max(config_.smoothing_radius_m, config_.particle_radius_m * 2.2f);
  const float h2 = h * h, inv_h = 1.0f / h, h6 = h2 * h2 * h2, h9 = h6 * h2 * h;
  const float poly6_c = 315.0f / (64.0f * kPi * h9), spiky_c = -45.0f / (kPi * h6);
  const float dq = clampf(config_.scorr_dq_ratio, 0.05f, 0.6f) * h;
  const float w_dq = std::max(1e-12f, poly6_w(dq * dq, h2, poly6_c));
  const float max_corr = 0.35f * config_.particle_radius_m, drag_cd = std::max(0.0f, config_.air_drag_coeff);

  pbf_pred_pos_.resize(n); pbf_delta_pos_.resize(n); pbf_new_vel_.resize(n);
  pbf_lambda_.assign(n, 0.0f); pbf_cell_hash_.resize(n); pbf_cell_coord_.resize(n); pbf_sorted_idx_.resize(n);

  run_parallel_range(0u, n, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      auto& p = particles_[i];
      V3 vel = to_v3(p.velocity) + grav * dt;
      const float sp = len3(vel);
      if (sp > 1e-5f && drag_cd > 0.0f) {
        const float kd = (3.0f * kAirRho * drag_cd) /
                         (8.0f * std::max(100.0f, get_rheology(p.species_id).rest_density_kg_m3) * std::max(0.0003f, p.radius_m));
        vel = vel * (1.0f / (1.0f + kd * sp * dt));
      }
      const float sp2 = len3(vel);
      if (sp2 > 14.0f) vel = vel * (14.0f / sp2);
      p.velocity = to_a3(vel);
      pbf_pred_pos_[i] = to_a3(to_v3(p.position) + vel * dt);
      p.age_s += dt;
      if (p.detach_grace_s > 0.0f) p.detach_grace_s = std::max(0.0f, p.detach_grace_s - dt);
    }
  }, 64u);

  run_parallel_range(0u, n, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const auto cc = cell_coord(to_v3(pbf_pred_pos_[i]), inv_h);
      pbf_cell_coord_[i] = cc; pbf_cell_hash_[i] = hash_cell(cc[0], cc[1], cc[2], kPbfHashMask);
    }
  }, 64u);
  std::fill(pbf_cell_counts_.begin(), pbf_cell_counts_.end(), 0u);
  for (size_t i = 0u; i < n; ++i) pbf_cell_counts_[pbf_cell_hash_[i]] += 1u;
  uint32_t run = 0u;
  for (uint32_t hk = 0u; hk < kPbfHashTableSize; ++hk) {
    pbf_cell_start_[hk] = run; run += pbf_cell_counts_[hk]; pbf_cell_end_[hk] = run;
  }
  std::vector<uint32_t> cur = pbf_cell_start_;
  for (size_t i = 0u; i < n; ++i) pbf_sorted_idx_[cur[pbf_cell_hash_[i]]++] = static_cast<uint32_t>(i);

  auto for_each_nb = [&](size_t i, const V3& pi_pos, auto&& fn) {
    const auto cc = pbf_cell_coord_[i];
    for (int32_t dx = -1; dx <= 1; ++dx)
      for (int32_t dy = -1; dy <= 1; ++dy)
        for (int32_t dz = -1; dz <= 1; ++dz) {
          const int32_t nx = cc[0] + dx, ny = cc[1] + dy, nz = cc[2] + dz;
          const uint32_t hk = hash_cell(nx, ny, nz, kPbfHashMask);
          for (uint32_t s = pbf_cell_start_[hk]; s < pbf_cell_end_[hk]; ++s) {
            const uint32_t j = pbf_sorted_idx_[s];
            if (j == i) continue;
            const auto& jcc = pbf_cell_coord_[j];
            if (jcc[0] != nx || jcc[1] != ny || jcc[2] != nz) continue;
            const V3 diff = pi_pos - to_v3(pbf_pred_pos_[j]);
            const float r2 = len2_3(diff);
            if (r2 < h2 && r2 > 1e-14f) fn(j, diff, r2, std::sqrt(r2));
          }
        }
  };

  for (uint32_t iter = 0u; iter < std::max(1u, config_.pbf_iterations); ++iter) {
    run_parallel_range(0u, n, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        const auto& pi = particles_[i];
        const float rho0 = std::max(100.0f, get_rheology(pi.species_id).rest_density_kg_m3), ir0 = 1.0f / rho0;
        const V3 pos_i = to_v3(pbf_pred_pos_[i]);
        float rho_i = pi.mass_kg * poly6_w(0.0f, h2, poly6_c), sum_g2 = 0.0f;
        V3 grad_i{0.0f, 0.0f, 0.0f};
        for_each_nb(i, pos_i, [&](uint32_t j, const V3& diff, float r2, float r) {
          const float mj = particles_[j].mass_kg;
          rho_i += mj * poly6_w(r2, h2, poly6_c);
          const V3 gij = spiky_grad(diff, r, h, spiky_c) * (mj * ir0);
          grad_i = grad_i + gij; sum_g2 += dot3(gij, gij);
        });
        particles_[i].density_kg_m3 = std::max(rho_i, rho0 * 0.1f);
        const float ci = std::max(0.0f, rho_i * ir0 - 1.0f);
        pbf_lambda_[i] = (ci > 0.0f) ? (-ci / (sum_g2 + dot3(grad_i, grad_i) + std::max(1e-3f, config_.pbf_cfm_eps))) : 0.0f;
      }
    }, 64u);

    const bool do_coh = (iter == 0u);
    run_parallel_range(0u, n, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        const auto& pi = particles_[i]; const auto& r_i = get_rheology(pi.species_id);
        const float rho0 = std::max(100.0f, r_i.rest_density_kg_m3), ir0 = 1.0f / rho0;
        const V3 pos_i = to_v3(pbf_pred_pos_[i]);
        V3 dp{0.0f, 0.0f, 0.0f};
        for_each_nb(i, pos_i, [&](uint32_t j, const V3& diff, float r2, float r) {
          const float rat = poly6_w(r2, h2, poly6_c) / w_dq;
          const float sc = -config_.scorr_k * (rat * rat) * (rat * rat);
          dp = dp + spiky_grad(diff, r, h, spiky_c) * (particles_[j].mass_kg * ir0 * (pbf_lambda_[i] + pbf_lambda_[j] + sc));
          if (do_coh && particles_[j].species_id == pi.species_id) {
            const float kij = (2.0f * rho0) / std::max(100.0f, pi.density_kg_m3 + particles_[j].density_kg_m3);
            const float c_mag = clampf((r_i.surface_tension_n_m * dt * dt / std::max(pi.mass_kg, 1e-9f)) *
                                       kij * akinci_cohesion_w(r, h) * 1.15f, -0.15f * max_corr, 0.15f * max_corr);
            dp = dp - diff * (c_mag / r);
          }
        });
        const float dl = len3(dp);
        if (dl > max_corr) dp = dp * (max_corr / dl);
        pbf_delta_pos_[i] = is_fin3(dp) ? to_a3(dp) : std::array<float, 3>{0.0f, 0.0f, 0.0f};
      }
    }, 64u);
    run_parallel_range(0u, n, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) pbf_pred_pos_[i] = to_a3(to_v3(pbf_pred_pos_[i]) + to_v3(pbf_delta_pos_[i]));
    }, 64u);
  }

  const float inv_dt = 1.0f / std::max(dt, 1e-6f);
  run_parallel_range(0u, n, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      V3 v = (to_v3(pbf_pred_pos_[i]) - to_v3(particles_[i].position)) * inv_dt;
      const float sp = len3(v); if (sp > 15.0f) v = v * (15.0f / sp);
      particles_[i].velocity = is_fin3(v) ? to_a3(v) : std::array<float, 3>{0.0f, 0.0f, 0.0f};
    }
  }, 64u);

  run_parallel_range(0u, n, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const auto& pi = particles_[i]; const auto& rheo = get_rheology(pi.species_id);
      const V3 pos_i = to_v3(pbf_pred_pos_[i]), vel_i = to_v3(pi.velocity);
      V3 xsph{0.0f, 0.0f, 0.0f}; float s_num = 0.0f, s_den = 0.0f;
      for_each_nb(i, pos_i, [&](uint32_t j, const V3& diff, float r2, float r) {
        const float vj = particles_[j].mass_kg / std::max(particles_[j].density_kg_m3, 100.0f);
        const float wij = poly6_w(r2, h2, poly6_c);
        const V3 dv = to_v3(particles_[j].velocity) - vel_i;
        xsph = xsph + dv * (vj * wij);
        s_num += vj * len3(dv) * len3(spiky_grad(diff, r, h, spiky_c));
        s_den += vj * wij;
      });
      const float gd = (s_den > 1e-6f) ? (s_num / std::max(1.0f, s_den)) : 0.0f;
      const float mu = evaluate_carreau_yasuda_viscosity(rheo, gd);
      particles_[i].shear_rate_inv_s = gd; particles_[i].effective_viscosity_pa_s = mu;
      pbf_new_vel_[i] = to_a3(vel_i + xsph * clampf(0.01f + 0.44f * (1.0f - std::exp(-mu / 0.12f)), 0.01f, 0.45f));
    }
  }, 64u);
  for (size_t i = 0u; i < n; ++i) particles_[i].velocity = pbf_new_vel_[i];
}

void BioFluidSolver::resolve_particle_collisions(float dt) {
  const size_t n = particles_.size();
  if (n == 0u) return;
  std::vector<ParticleSurfaceHit> hits(n);

  run_parallel_range(0u, n, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const auto& p = particles_[i];
      if (!p.active) continue;
      const V3 p0 = to_v3(p.position), p1 = to_v3(pbf_pred_pos_[i]);
      const float pad = p.radius_m * 1.4f + 0.002f;
      const V3 qmin{std::min(p0.x, p1.x) - pad, std::min(p0.y, p1.y) - pad, std::min(p0.z, p1.z) - pad};
      const V3 qmax{std::max(p0.x, p1.x) + pad, std::max(p0.y, p1.y) + pad, std::max(p0.z, p1.z) + pad};
      float best_d = std::numeric_limits<float>::max();
      ParticleSurfaceHit best{};
      for (size_t si = 0u; si < surfaces_.size(); ++si) {
        const auto& mesh = surfaces_[si]; const auto& ac = surface_accels_[si];
        if (mesh.indices.empty()) continue;
        if (p.detach_grace_s > 0.0f && p.last_detached_surface_id == static_cast<int32_t>(mesh.surface_id)) continue;
        if (qmax.x < ac.aabb_min[0] || qmin.x > ac.aabb_max[0] || qmax.y < ac.aabb_min[1] ||
            qmin.y > ac.aabb_max[1] || qmax.z < ac.aabb_min[2] || qmin.z > ac.aabb_max[2]) continue;
        for_each_tri_box(ac, qmin, qmax, [&](uint32_t ti) {
          const V3 a = to_v3(mesh.positions[mesh.indices[ti * 3u]]);
          const V3 bp = to_v3(mesh.positions[mesh.indices[ti * 3u + 1u]]);
          const V3 c = to_v3(mesh.positions[mesh.indices[ti * 3u + 2u]]);
          const V3 tn = to_v3(ac.tri_normals[ti]);
          float st = 0.0f; std::array<float, 3> sb{};
          if (seg_hit_tri(p0, p1, a, bp, c, st, sb)) {
            const V3 hp = p0 + (p1 - p0) * st; const float d = len3(hp - p0) * 0.25f;
            if (d < best_d) { best_d = d; best = {true, si, ti, hp, tn, sb}; }
            return;
          }
          std::array<float, 3> bary{};
          const V3 cp = closest_pt_tri(p1, a, bp, c, bary); const float d = len3(p1 - cp);
          if (d <= p.radius_m * 1.15f && d < best_d) { best_d = d; best = {true, si, ti, cp, tn, bary}; }
        });
      }
      hits[i] = best;
    }
  }, 64u);

  for (size_t i = 0u; i < n; ++i) {
    auto& p = particles_[i];
    if (!p.active) continue;
    p.position = pbf_pred_pos_[i];
    if (hits[i].hit) {
      const auto& h = hits[i]; const auto& mesh = surfaces_[h.surface_idx];
      auto& field = surface_fields_[h.surface_idx]; const auto& rheo = get_rheology(p.species_id);
      const float adh_fac = clampf(0.5f * (1.0f + eff_wetting_cos_theta(rheo, mesh.wettability_01)), 0.12f, 1.0f);
      const float hcap = cap_ret_h(rheo, mesh.wettability_01) * (0.76f + 0.34f * adh_fac);
      const uint32_t tv[3] = {mesh.indices[h.tri_idx * 3u], mesh.indices[h.tri_idx * 3u + 1u], mesh.indices[h.tri_idx * 3u + 2u]};
      float cap[3]{}, tot_cap = 0.0f, add_v[3]{};
      for (int k = 0; k < 3; ++k) { cap[k] = std::max(0.0f, hcap * field.vertex_area_m2[tv[k]] - field.volume_m3[tv[k]]); tot_cap += cap[k]; }
      const float want = std::min(p.volume_m3, tot_cap); float rem = want, absorbed = 0.0f;
      for (int k = 0; k < 3; ++k) { add_v[k] = std::min(want * h.bary[static_cast<size_t>(k)], cap[k]); rem -= add_v[k]; }
      for (int k = 0; k < 3 && rem > 1e-13f; ++k) { const float ex = std::min(rem, std::max(0.0f, cap[k] - add_v[k])); add_v[k] += ex; rem -= ex; }
      for (int k = 0; k < 3; ++k) if (add_v[k] > 0.0f) { add_surf_vol(field, tv[k], add_v[k], p.species_id); absorbed += add_v[k]; }
      p.volume_m3 = std::max(0.0f, p.volume_m3 - absorbed);
      if (p.volume_m3 <= 1e-12f) { p.active = false; p.volume_m3 = 0.0f; continue; }
      p.mass_kg = p.volume_m3 * rheo.rest_density_kg_m3;
      p.radius_m = clampf(sphere_rad(p.volume_m3), 0.0003f, 0.015f);
      const V3 pd = (dot3(to_v3(p.position) - h.closest_pt, h.normal) >= 0.0f) ? h.normal : neg3(h.normal);
      p.position = to_a3(h.closest_pt + pd * (p.radius_m * 1.02f));
      V3 v = to_v3(p.velocity); const float vn = dot3(v, pd); if (vn < 0.0f) v = v - pd * vn;
      // Furmidge-Kawasaki contact-angle hysteresis pinning on beaded/sliding skin droplets.
      const float vt = len3(v);
      const float dv_hyst = (rheo.surface_tension_n_m * kPi * p.radius_m * 0.22f * (1.0f - 0.50f * adh_fac) /
                             std::max(p.mass_kg, 1e-9f)) * dt;
      const float damp = clampf(0.88f / (1.0f + rheo.viscosity_zero_pa_s * 2.0f), 0.35f, 0.92f);
      p.velocity = (vt > dv_hyst && vt > 1e-6f) ? to_a3(v * (((vt - dv_hyst) / vt) * damp))
                                                : std::array<float, 3>{0.0f, 0.0f, 0.0f};
    }
    if (config_.enable_floor && p.active && (p.position[1] - p.radius_m) <= config_.floor_y_m && p.velocity[1] <= 0.0f) {
      absorb_into_puddle(p.position, p.volume_m3, p.species_id);
      p.active = false; p.volume_m3 = 0.0f;
    }
  }
}

void BioFluidSolver::step_surface_films(float dt) {
  const V3 grav = to_v3(config_.gravity_m_s2);
  const float g_mag = len3(grav);
  for (size_t s_idx = 0u; s_idx < surfaces_.size(); ++s_idx) {
    const auto& mesh = surfaces_[s_idx]; auto& field = surface_fields_[s_idx];
    const auto& ac = surface_accels_[s_idx]; const size_t nv = mesh.positions.size();
    if (nv == 0u) continue;
    std::vector<float> out_flux(ac.adj_neighbors.size(), 0.0f), total_out(nv, 0.0f), new_vol(nv, 0.0f);
    std::vector<uint32_t> new_sp(nv, 0u);

    run_parallel_range(0u, nv, [&](size_t b, size_t e) {
      std::vector<float> drives;
      for (size_t v = b; v < e; ++v) {
        if (field.volume_m3[v] <= 1e-15f) { field.rivulet_velocity[v] = {0.0f, 0.0f, 0.0f}; continue; }
        const auto& rheo = get_rheology(field.species_id[v]);
        const V3 pv = to_v3(mesh.positions[v]), nrm = to_v3(mesh.normals[v]);
        const float g_tan = len3(grav - nrm * dot3(grav, nrm));
        const float slope_sin = clamp01(g_tan / std::max(g_mag, 0.1f));
        const float cos_th = eff_wetting_cos_theta(rheo, mesh.wettability_01);
        const float h_i = field.thickness_m[v], h_pin_base = cap_pin_h(rheo, mesh.wettability_01);
        // Slope- and wetting-angle-dependent contact-angle hysteresis depinning threshold.
        const float h_pin = h_pin_base * (1.0f + 0.55f * (1.0f - slope_sin) * clamp01(0.65f - 0.45f * cos_th));
        const float h_mob = std::max(0.0f, h_i - h_pin);
        if (h_mob <= 1e-9f) { field.rivulet_velocity[v] = {0.0f, 0.0f, 0.0f}; continue; }
        const float h_crest = h_mob * (1.0f + 0.75f * std::sin(clampf(rheo.contact_angle_deg, 5.0f, 165.0f) * kDeg2Rad));
        float mu = std::max(1e-5f, rheo.viscosity_zero_pa_s);
        for (int k = 0; k < 2; ++k)
          mu = evaluate_carreau_yasuda_viscosity(rheo, (rheo.rest_density_kg_m3 * std::max(g_tan, 0.5f) * h_crest) / std::max(mu, 1e-5f));

        const float lvl_sc = 0.25f / (1.0f + g_tan * 0.85f);
        const uint32_t eb = ac.adj_offsets[v], ee = ac.adj_offsets[v + 1u];
        drives.resize(ee - eb);
        float max_d = 0.0f;
        for (uint32_t sl = eb; sl < ee; ++sl) {
          const uint32_t nb = ac.adj_neighbors[sl]; const float el = ac.adj_edge_len[sl];
          const float gd = std::max(0.0f, dot3(grav, (to_v3(mesh.positions[nb]) - pv) * (1.0f / el)));
          // Pre-wetted downhill tracks lower contact-angle hysteresis -> coherent coalescing rivulets.
          const float wet_track = (gd > 0.0f) ? (1.0f + 0.18f * clamp01(field.thickness_m[nb] / std::max(h_pin_base, 1e-5f))) : 1.0f;
          const bool lat = (gd > 0.0f) || (g_tan <= 0.5f) || (h_i > 3.0f * h_pin);
          const float d = gd * wet_track + (lat ? (g_mag * std::max(0.0f, h_i - field.thickness_m[nb]) / std::max(el, 1e-4f) * lvl_sc) : 0.0f);
          drives[sl - eb] = d; max_d = std::max(max_d, d);
        }
        if (max_d <= 1e-6f) { field.rivulet_velocity[v] = {0.0f, 0.0f, 0.0f}; continue; }
        float sum_q = 0.0f; V3 vacc{0.0f, 0.0f, 0.0f};
        for (uint32_t sl = eb; sl < ee; ++sl) {
          const float d = drives[sl - eb];
          if (d <= 1e-6f) continue;
          const V3 dir = (to_v3(mesh.positions[ac.adj_neighbors[sl]]) - pv) * (1.0f / ac.adj_edge_len[sl]);
          const float u = std::min((rheo.rest_density_kg_m3 * d * h_crest * h_crest) / (3.0f * mu) * std::pow(d / max_d, 1.5f), 1.6f);
          const float q = u * h_mob * ac.adj_edge_width[sl] * dt;
          out_flux[sl] = q; sum_q += q; vacc = vacc + dir * (u * q);
        }
        const float max_out = 0.45f * h_mob * field.vertex_area_m2[v];
        if (sum_q > max_out && sum_q > 1e-18f) {
          const float sc = max_out / sum_q;
          for (uint32_t sl = eb; sl < ee; ++sl) out_flux[sl] *= sc;
          vacc = vacc * sc; sum_q = max_out;
        }
        total_out[v] = sum_q;
        field.rivulet_velocity[v] = (sum_q > 1e-18f) ? to_a3(vacc * (1.0f / sum_q)) : std::array<float, 3>{0.0f, 0.0f, 0.0f};
      }
    }, 64u);

    run_parallel_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t v = b; v < e; ++v) {
        const float stay = std::max(0.0f, field.volume_m3[v] - total_out[v]);
        float acc = stay, best_c = stay; uint32_t best_sp = field.species_id[v];
        for (uint32_t sl = ac.adj_offsets[v]; sl < ac.adj_offsets[v + 1u]; ++sl) {
          const float iq = out_flux[ac.adj_rev_slot[sl]];
          if (iq <= 0.0f) continue;
          acc += iq;
          const uint32_t nb = ac.adj_neighbors[sl];
          if (iq > best_c && field.species_id[nb] != 0u) { best_c = iq; best_sp = field.species_id[nb]; }
        }
        new_vol[v] = acc; new_sp[v] = (acc > 1e-15f) ? best_sp : 0u;
      }
    }, 64u);

    for (size_t v = 0u; v < nv; ++v) {
      float vol = new_vol[v]; const uint32_t sp = new_sp[v];
      if (vol > 1e-15f && (config_.enable_evaporation || config_.enable_absorption)) {
        const auto& rheo = get_rheology(sp);
        if (config_.enable_evaporation && rheo.evaporation_rate_m_s > 0.0f) {
          const float dv = std::min(vol, field.vertex_area_m2[v] * rheo.evaporation_rate_m_s * dt);
          vol -= dv; total_evaporated_volume_m3_ += static_cast<double>(dv);
        }
        if (config_.enable_absorption && mesh.porosity_01 > 0.0f && rheo.porosity_absorption_rate > 0.0f) {
          const float dv = std::min(vol, vol * mesh.porosity_01 * rheo.porosity_absorption_rate * dt);
          vol -= dv; total_absorbed_volume_m3_ += static_cast<double>(dv);
        }
      }
      field.volume_m3[v] = vol; field.thickness_m[v] = vol / field.vertex_area_m2[v];
      field.wetness_01[v] = vis_wet(field.thickness_m[v]); field.species_id[v] = (vol > 1e-15f) ? sp : 0u;
      if (field.detach_cooldown_s[v] > 0.0f) field.detach_cooldown_s[v] = std::max(0.0f, field.detach_cooldown_s[v] - dt);
    }
  }
}

void BioFluidSolver::step_overhang_detachment(float dt) {
  (void)dt;
  if (!config_.enable_overhang_dripping) return;
  const V3 grav = to_v3(config_.gravity_m_s2); const float g_mag = len3(grav);
  if (g_mag < 0.05f) return;
  const V3 g_hat = grav * (1.0f / g_mag);
  const float v_tgt = sphere_vol(config_.particle_radius_m), v_min = 0.15f * v_tgt;
  struct Cand { float r; uint32_t v; float hd; };
  std::vector<Cand> cands;

  for (size_t si = 0u; si < surfaces_.size(); ++si) {
    const auto& mesh = surfaces_[si]; auto& field = surface_fields_[si]; const auto& ac = surface_accels_[si];
    cands.clear();
    for (size_t v = 0u; v < mesh.positions.size(); ++v) {
      if (field.volume_m3[v] <= 1e-12f || field.detach_cooldown_s[v] > 0.0f) continue;
      const float dd = dot3(to_v3(mesh.normals[v]), g_hat);
      if (dd <= 0.25f) continue;
      const auto& rheo = get_rheology(field.species_id[v]);
      const float lc = std::sqrt(std::max(rheo.surface_tension_n_m, 0.005f) / (std::max(rheo.rest_density_kg_m3, 100.0f) * g_mag));
      const float hd = (0.32f * lc * (0.5f + 0.5f * mesh.wettability_01)) / std::max(0.25f, dd);
      if (field.thickness_m[v] > hd) cands.push_back({field.thickness_m[v] / std::max(hd, 1e-6f), static_cast<uint32_t>(v), hd});
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return (a.r != b.r) ? (a.r > b.r) : (a.v < b.v); });
    for (const auto& c : cands) {
      if (particles_.size() >= config_.max_particles || field.thickness_m[c.v] <= c.hd) continue;
      const uint32_t sp = field.species_id[c.v];
      const float sx = std::max(0.0f, (field.thickness_m[c.v] - 0.45f * c.hd) * field.vertex_area_m2[c.v]);
      float nbs = 0.0f;
      for (uint32_t sl = ac.adj_offsets[c.v]; sl < ac.adj_offsets[c.v + 1u]; ++sl) {
        const uint32_t nb = ac.adj_neighbors[sl];
        nbs += 0.5f * std::max(0.0f, (field.thickness_m[nb] - 0.30f * c.hd) * field.vertex_area_m2[nb]);
      }
      const float want = std::min(v_tgt, sx + nbs);
      if (want < v_min) continue;
      float drawn = std::min(want, sx);
      add_surf_vol(field, c.v, -drawn, sp);
      if (want - drawn > 1e-13f && nbs > 1e-13f) {
        const float fr = clamp01((want - drawn) / nbs);
        for (uint32_t sl = ac.adj_offsets[c.v]; sl < ac.adj_offsets[c.v + 1u]; ++sl) {
          const uint32_t nb = ac.adj_neighbors[sl];
          const float tk = std::min(field.volume_m3[nb],
              0.5f * std::max(0.0f, (field.thickness_m[nb] - 0.30f * c.hd) * field.vertex_area_m2[nb]) * fr);
          if (tk > 0.0f) { add_surf_vol(field, nb, -tk, sp); drawn += tk; }
        }
      }
      if (drawn <= 1e-12f) continue;
      field.detach_cooldown_s[c.v] = 0.03f;
      const float rd = clampf(sphere_rad(drawn), 0.0004f, 0.012f);
      auto drop = make_p_rec(to_v3(mesh.positions[c.v]) + to_v3(mesh.normals[c.v]) * (rd + 0.0005f),
                             to_v3(mesh.velocities[c.v]) + g_hat * 0.025f, drawn, get_rheology(sp), sp);
      drop.radius_m = rd; drop.last_detached_surface_id = static_cast<int32_t>(mesh.surface_id); drop.detach_grace_s = 0.045f;
      particles_.push_back(drop); ++total_overhang_drops_;
    }
  }
}

void BioFluidSolver::absorb_into_puddle(const std::array<float, 3>& pos, float volume_m3, uint32_t species_id) {
  if (volume_m3 <= 0.0f) return;
  const float r_d = std::max(0.001f, sphere_rad(volume_m3));
  int32_t best = -1; float bd2 = std::numeric_limits<float>::max();
  for (size_t i = 0u; i < puddles_.size(); ++i) {
    if (!puddles_[i].active) continue;
    const float dx = pos[0] - puddles_[i].center[0], dz = pos[2] - puddles_[i].center[2], mr = puddles_[i].radius_m + r_d * 3.0f;
    if (dx * dx + dz * dz <= mr * mr && dx * dx + dz * dz < bd2) { bd2 = dx * dx + dz * dz; best = static_cast<int32_t>(i); }
  }
  if (best >= 0) {
    auto& pd = puddles_[static_cast<size_t>(best)]; const float nv = pd.volume_m3 + volume_m3;
    if (volume_m3 > pd.volume_m3) pd.species_id = species_id;
    pd.center = {(pd.center[0] * pd.volume_m3 + pos[0] * volume_m3) / nv, config_.floor_y_m,
                 (pd.center[2] * pd.volume_m3 + pos[2] * volume_m3) / nv};
    pd.volume_m3 = nv; pd.height_m = nv / std::max(1e-10f, kPuddleAlpha * kPi * pd.radius_m * pd.radius_m);
    return;
  }
  FloorPuddle pd{}; pd.puddle_id = next_puddle_id_++; pd.center = {pos[0], config_.floor_y_m, pos[2]};
  pd.volume_m3 = volume_m3; pd.radius_m = std::max(r_d * 1.35f, 0.002f);
  pd.height_m = volume_m3 / std::max(1e-10f, kPuddleAlpha * kPi * pd.radius_m * pd.radius_m);
  pd.species_id = species_id; pd.active = true; puddles_.push_back(pd);
}

void BioFluidSolver::step_floor_puddles(float dt) {
  if (puddles_.empty()) return;
  const float g_mag = std::max(0.1f, len3(to_v3(config_.gravity_m_s2)));
  const float wet_sc = 0.65f + 0.70f * (1.0f - clamp01(config_.floor_wettability_01));
  for (auto& pd : puddles_) {
    if (!pd.active || pd.volume_m3 <= 1e-14f) continue;
    pd.age_s += dt; const auto& rheo = get_rheology(pd.species_id);
    if (config_.enable_evaporation && rheo.evaporation_rate_m_s > 0.0f) {
      const float dv = std::min(pd.volume_m3, kPi * pd.radius_m * pd.radius_m * rheo.evaporation_rate_m_s * dt);
      pd.volume_m3 -= dv; total_evaporated_volume_m3_ += static_cast<double>(dv);
      if (pd.volume_m3 <= 1e-14f) { pd.active = false; continue; }
    }
    const float r_eq = std::sqrt(pd.volume_m3 / std::max(1e-10f, kPuddleAlpha * kPi * puddle_eq_h(rheo, g_mag) * wet_sc));
    const float alpha = 1.0f - std::exp(-dt / clampf(0.12f + 1.4f * rheo.viscosity_zero_pa_s / std::max(rheo.surface_tension_n_m, 0.02f), 0.08f, 6.0f));
    pd.radius_m = (r_eq > pd.radius_m) ? (pd.radius_m + (r_eq - pd.radius_m) * alpha)
                                       : std::max(0.0015f, pd.radius_m + (r_eq - pd.radius_m) * (alpha * 0.25f));
    pd.height_m = pd.volume_m3 / std::max(1e-10f, kPuddleAlpha * kPi * pd.radius_m * pd.radius_m);
  }
  for (size_t i = 0u; i < puddles_.size(); ++i)
    for (size_t j = i + 1u; j < puddles_.size(); ++j) {
      if (!puddles_[i].active || !puddles_[j].active) continue;
      const float dx = puddles_[j].center[0] - puddles_[i].center[0], dz = puddles_[j].center[2] - puddles_[i].center[2];
      if (std::sqrt(dx * dx + dz * dz) < (puddles_[i].radius_m + puddles_[j].radius_m) * 0.85f) {
        auto& dst = (puddles_[i].volume_m3 >= puddles_[j].volume_m3) ? puddles_[i] : puddles_[j];
        auto& src = (puddles_[i].volume_m3 >= puddles_[j].volume_m3) ? puddles_[j] : puddles_[i];
        const float vt = dst.volume_m3 + src.volume_m3;
        dst.center[0] = (dst.center[0] * dst.volume_m3 + src.center[0] * src.volume_m3) / vt;
        dst.center[2] = (dst.center[2] * dst.volume_m3 + src.center[2] * src.volume_m3) / vt;
        dst.radius_m = std::sqrt(dst.radius_m * dst.radius_m + src.radius_m * src.radius_m);
        dst.volume_m3 = vt; dst.height_m = vt / std::max(1e-10f, kPuddleAlpha * kPi * dst.radius_m * dst.radius_m);
        src.volume_m3 = 0.0f; src.active = false;
      }
    }
}

void BioFluidSolver::step_contact_probes(float dt) {
  std::vector<uint32_t> cand_v;
  for (auto& probe : probes_) {
    if (!probe.active) continue;
    const V3 pp = to_v3(probe.position);
    const float cr = probe.radius_m * 1.25f, cr2 = cr * cr;
    // Wetted fingertip contact cap area (~0.5 * pi * r^2) keeps carried film thickness physical.
    const float a_cap = 0.5f * kPi * probe.radius_m * probe.radius_m, wp = std::max(0.05f, probe.wettability_01);
    bool touch = false; int32_t bsid = -1; uint32_t bv = 0u, bsp = probe.species_id;
    V3 bpt = pp; float bd2 = std::numeric_limits<float>::max();

    for (size_t si = 0u; si < surfaces_.size(); ++si) {
      const auto& mesh = surfaces_[si]; auto& fld = surface_fields_[si]; const auto& ac = surface_accels_[si];
      if (mesh.positions.empty() || pp.x + cr < ac.aabb_min[0] || pp.x - cr > ac.aabb_max[0] ||
          pp.y + cr < ac.aabb_min[1] || pp.y - cr > ac.aabb_max[1] || pp.z + cr < ac.aabb_min[2] || pp.z - cr > ac.aabb_max[2]) continue;
      cand_v.clear();
      for_each_tri_box(ac, pp - V3{cr, cr, cr}, pp + V3{cr, cr, cr}, [&](uint32_t ti) {
        cand_v.push_back(mesh.indices[ti * 3u]); cand_v.push_back(mesh.indices[ti * 3u + 1u]); cand_v.push_back(mesh.indices[ti * 3u + 2u]);
      });
      std::sort(cand_v.begin(), cand_v.end());
      cand_v.erase(std::unique(cand_v.begin(), cand_v.end()), cand_v.end());

      struct CV { uint32_t vi; float w; };
      std::vector<CV> touched; float wsum = 0.0f;
      for (uint32_t vi : cand_v) {
        const V3 vp = to_v3(mesh.positions[vi]); const float d2 = len2_3(vp - pp);
        if (d2 > cr2) continue;
        const float w = clampf(1.0f - std::sqrt(d2) / cr, 0.1f, 1.0f);
        touched.push_back({vi, w}); wsum += w;
        if (d2 < bd2) {
          bd2 = d2; bsid = static_cast<int32_t>(mesh.surface_id); bv = vi; bpt = vp;
          if (fld.species_id[vi] != 0u) bsp = fld.species_id[vi];
        }
      }
      if (touched.empty()) continue;
      touch = true;
      const float ws = clampf(mesh.wettability_01 + 0.35f * mesh.porosity_01, 0.05f, 1.35f);
      const float inv_w = 1.0f / std::max(wsum, 1e-6f), ip = (1.0f / ws) + (1.0f / wp);
      const float v_wipe = len3(to_v3(probe.velocity));
      for (const auto& tv : touched) {
        const float h_probe = probe.carried_volume_m3 / std::max(a_cap, 1e-8f);
        const float dp = (fld.thickness_m[tv.vi] / ws) - (h_probe / wp);
        const uint32_t sp = (dp > 0.0f) ? fld.species_id[tv.vi] : probe.species_id;
        if (std::fabs(dp) <= 1e-9f || sp == 0u) continue;
        const auto& rheo = get_rheology(sp);
        const float h_gap = std::max(0.00015f, 0.5f * (fld.thickness_m[tv.vi] + h_probe));
        const float mu_eff = evaluate_carreau_yasuda_viscosity(rheo, v_wipe / h_gap);
        const float visc_drag = clamp01(std::log10(1.0f + mu_eff * 15.0f));
        const float kx = 24.0f / (1.0f + 2.0f * std::sqrt(std::max(mu_eff, 0.001f)));
        const float rv = kx * tv.w * dt * (std::fabs(dp) / ip) * std::min(fld.vertex_area_m2[tv.vi], a_cap);
        if (dp > 0.0f && fld.volume_m3[tv.vi] > 0.0f) {
          const float part_up = clampf(0.42f + 0.14f * (wp / (ws + wp)) - 0.10f * visc_drag, 0.22f, 0.54f);
          const float dv = std::min(rv, part_up * fld.volume_m3[tv.vi]);
          add_surf_vol(fld, tv.vi, -dv, sp);
          if (probe.species_id == 0u || dv >= probe.carried_volume_m3 * 0.5f) probe.species_id = sp;
          probe.carried_volume_m3 += dv; bsp = sp;
        } else if (dp < 0.0f && probe.carried_volume_m3 > 0.0f) {
          const float part_dn = clampf(0.40f + 0.16f * (ws / (ws + wp)) - 0.10f * visc_drag, 0.22f, 0.56f);
          const float dv = std::min(rv, part_dn * probe.carried_volume_m3 * (tv.w * inv_w));
          probe.carried_volume_m3 = std::max(0.0f, probe.carried_volume_m3 - dv);
          add_surf_vol(fld, tv.vi, dv, probe.species_id);
          if (probe.carried_volume_m3 <= 1e-15f) probe.species_id = 0u;
        }
      }
    }

    if (config_.enable_floor && (pp.y - probe.radius_m) <= (config_.floor_y_m + 0.005f)) {
      const float wf = std::max(0.05f, config_.floor_wettability_01), ip = (1.0f / wf) + (1.0f / wp);
      for (auto& pd : puddles_) {
        if (!pd.active || pd.volume_m3 <= 1e-14f) continue;
        const float dx = pp.x - pd.center[0], dz = pp.z - pd.center[2], rc = pd.radius_m + probe.radius_m;
        if (dx * dx + dz * dz > rc * rc) continue;
        const float dp = (pd.height_m / wf) - (probe.carried_volume_m3 / (std::max(a_cap, 1e-8f) * wp));
        const uint32_t sp = (dp > 0.0f) ? pd.species_id : probe.species_id;
        if (sp == 0u) continue;
        const float rv = (16.0f / (1.0f + 2.2f * std::sqrt(std::max(get_rheology(sp).viscosity_zero_pa_s, 0.001f)))) *
                         dt * (std::fabs(dp) / ip) * a_cap;
        if (dp > 0.0f) {
          const float dv = std::min(rv, 0.35f * pd.volume_m3); pd.volume_m3 -= dv;
          if (probe.species_id == 0u || dv >= probe.carried_volume_m3 * 0.5f) probe.species_id = sp;
          probe.carried_volume_m3 += dv;
        } else if (dp < 0.0f && probe.carried_volume_m3 > 0.0f) {
          const float dv = std::min(rv, 0.35f * probe.carried_volume_m3);
          probe.carried_volume_m3 -= dv; pd.volume_m3 += dv;
          if (probe.carried_volume_m3 <= 1e-15f) probe.species_id = 0u;
        }
        pd.height_m = pd.volume_m3 / std::max(1e-10f, kPuddleAlpha * kPi * pd.radius_m * pd.radius_m);
      }
    }

    if (!touch && probe.in_contact && probe.last_contact_surface_id >= 0 && config_.enable_filaments) {
      const uint32_t sp = (probe.species_id != 0u) ? probe.species_id : probe.last_contact_species_id;
      const auto& rheo = get_rheology(sp);
      const int32_t si = find_surface_index(static_cast<uint32_t>(probe.last_contact_surface_id));
      if (sp != 0u && si >= 0 && rheo.extensional_relaxation_s > 1e-4f && rheo.max_filament_length_m > 1e-3f) {
        auto& fld = surface_fields_[static_cast<size_t>(si)]; const uint32_t vi = probe.last_contact_vertex;
        if (vi < fld.volume_m3.size()) {
          const float av = probe.carried_volume_m3 + fld.volume_m3[vi];
          if (av > 1e-10f) {
            const float want = clampf(av * 0.25f, 1e-10f, std::min(av * 0.50f, 4.0e-8f));
            float ts = std::min(want * 0.5f, fld.volume_m3[vi] * 0.5f);
            float tp = std::min(want - ts, probe.carried_volume_m3 * 0.5f);
            const float rem = want - (ts + tp);
            if (rem > 0.0f) {
              const float es = std::min(rem, std::max(0.0f, fld.volume_m3[vi] * 0.6f - ts)); ts += es;
              tp += std::min(rem - es, std::max(0.0f, probe.carried_volume_m3 * 0.6f - tp));
            }
            if (ts + tp > 1e-11f) {
              add_surf_vol(fld, vi, -ts, sp);
              probe.carried_volume_m3 = std::max(0.0f, probe.carried_volume_m3 - tp);
              if (probe.carried_volume_m3 <= 1e-15f) probe.species_id = 0u;
              (void)create_filament_internal(FilamentAnchorKind::SurfaceVertex, static_cast<uint32_t>(probe.last_contact_surface_id),
                  vi, surfaces_[static_cast<size_t>(si)].positions[vi], FilamentAnchorKind::ContactProbe, probe.probe_id, 0u,
                  probe.position, ts + tp, sp);
            }
          }
        }
      }
    }
    probe.in_contact = touch;
    if (touch) { probe.last_contact_surface_id = bsid; probe.last_contact_vertex = bv; probe.last_contact_point = to_a3(bpt); probe.last_contact_species_id = bsp; }
  }
}

void BioFluidSolver::step_surface_pair_bridging() {
  if (!config_.enable_filaments || surfaces_.size() < 2u) return;
  for (size_t sa = 0u; sa < surfaces_.size(); ++sa)
    for (size_t sb = sa + 1u; sb < surfaces_.size(); ++sb) {
      const auto& ma = surfaces_[sa]; const auto& mb = surfaces_[sb];
      const auto& aa = surface_accels_[sa]; const auto& ab = surface_accels_[sb];
      auto& fa = surface_fields_[sa]; auto& fb = surface_fields_[sb];
      const float pad = 0.014f;
      const bool near = !(aa.aabb_max[0] + pad < ab.aabb_min[0] || aa.aabb_min[0] - pad > ab.aabb_max[0] ||
                          aa.aabb_max[1] + pad < ab.aabb_min[1] || aa.aabb_min[1] - pad > ab.aabb_max[1] ||
                          aa.aabb_max[2] + pad < ab.aabb_min[2] || aa.aabb_min[2] - pad > ab.aabb_max[2]);
      PairContactMemory* mem = nullptr;
      for (auto& pc : pair_contacts_) if (pc.surf_a_id == ma.surface_id && pc.surf_b_id == mb.surface_id) { mem = &pc; break; }
      if (!near && (!mem || !mem->in_contact)) continue;
      float bd2 = std::numeric_limits<float>::max(); uint32_t bva = 0u, bvb = 0u, bsp = 0u;
      if (near) {
        for (size_t va = 0u; va < ma.positions.size(); ++va) {
          if (fa.thickness_m[va] <= 0.00004f) continue;
          const V3 pa = to_v3(ma.positions[va]);
          for (size_t vb = 0u; vb < mb.positions.size(); ++vb) {
            const float d2 = len2_3(pa - to_v3(mb.positions[vb]));
            if (d2 < bd2) { bd2 = d2; bva = static_cast<uint32_t>(va); bvb = static_cast<uint32_t>(vb); bsp = (fa.species_id[va] != 0u) ? fa.species_id[va] : fb.species_id[vb]; }
          }
        }
      }
      const bool touch = (bd2 <= 0.008f * 0.008f && bsp != 0u);
      if (!mem) { if (touch) pair_contacts_.push_back({ma.surface_id, mb.surface_id, bva, bvb, bsp, true}); continue; }
      if (mem->in_contact && !touch) {
        const auto& rheo = get_rheology(mem->species_id);
        if (rheo.extensional_relaxation_s > 1e-4f && rheo.max_filament_length_m > 1e-3f &&
            mem->vert_a < fa.volume_m3.size() && mem->vert_b < fb.volume_m3.size()) {
          const float av = fa.volume_m3[mem->vert_a] + fb.volume_m3[mem->vert_b];
          const float want = clampf(av * 0.25f, 0.0f, std::min(av * 0.5f, 4.0e-8f));
          const float ta = std::min(want * 0.5f, fa.volume_m3[mem->vert_a] * 0.5f);
          const float tb = std::min(want - ta, fb.volume_m3[mem->vert_b] * 0.5f);
          if (ta + tb > 1e-11f) {
            add_surf_vol(fa, mem->vert_a, -ta, mem->species_id); add_surf_vol(fb, mem->vert_b, -tb, mem->species_id);
            (void)create_filament_internal(FilamentAnchorKind::SurfaceVertex, ma.surface_id, mem->vert_a, ma.positions[mem->vert_a],
                FilamentAnchorKind::SurfaceVertex, mb.surface_id, mem->vert_b, mb.positions[mem->vert_b], ta + tb, mem->species_id);
          }
        }
        mem->in_contact = false;
      } else if (touch) { mem->in_contact = true; mem->vert_a = bva; mem->vert_b = bvb; mem->species_id = bsp; }
    }
}

std::array<float, 3> BioFluidSolver::resolve_anchor_position(
    FilamentAnchorKind kind, uint32_t id, uint32_t vi, const std::array<float, 3>& fb) const noexcept {
  if (kind == FilamentAnchorKind::SurfaceVertex) {
    const int32_t si = find_surface_index(id);
    if (si >= 0 && vi < surfaces_[static_cast<size_t>(si)].positions.size()) return surfaces_[static_cast<size_t>(si)].positions[vi];
  } else if (kind == FilamentAnchorKind::ContactProbe) {
    const int32_t pi = find_probe_index(id);
    if (pi >= 0) return probes_[static_cast<size_t>(pi)].position;
  }
  return fb;
}

void BioFluidSolver::deposit_volume_to_anchor(
    FilamentAnchorKind kind, uint32_t id, uint32_t vi, const std::array<float, 3>& fb, float vol, uint32_t sp) {
  if (vol <= 0.0f) return;
  if (kind == FilamentAnchorKind::SurfaceVertex) {
    const int32_t si = find_surface_index(id);
    if (si >= 0 && vi < surface_fields_[static_cast<size_t>(si)].volume_m3.size()) { add_surf_vol(surface_fields_[static_cast<size_t>(si)], vi, vol, sp); return; }
  } else if (kind == FilamentAnchorKind::ContactProbe) {
    const int32_t pi = find_probe_index(id);
    if (pi >= 0) { probes_[static_cast<size_t>(pi)].carried_volume_m3 += vol; if (probes_[static_cast<size_t>(pi)].species_id == 0u) probes_[static_cast<size_t>(pi)].species_id = sp; return; }
  }
  particles_.push_back(make_p_rec(to_v3(fb), {0.0f, 0.0f, 0.0f}, vol, get_rheology(sp), sp));
}

void BioFluidSolver::step_filaments(float dt) {
  if (filaments_.empty()) return;
  const V3 grav = to_v3(config_.gravity_m_s2); const float g_mag = len3(grav);
  const V3 g_hat = safe_norm3(grav, {0.0f, -1.0f, 0.0f});
  constexpr float kMinMidR = 0.00004f;
  for (auto& f : filaments_) {
    if (!f.active) continue;
    f.age_s += dt;
    f.anchor_a_pos = resolve_anchor_position(f.anchor_a_kind, f.anchor_a_id, f.anchor_a_vertex, f.anchor_a_pos);
    f.anchor_b_pos = resolve_anchor_position(f.anchor_b_kind, f.anchor_b_id, f.anchor_b_vertex, f.anchor_b_pos);
    const V3 pa = to_v3(f.anchor_a_pos), pb = to_v3(f.anchor_b_pos);
    const float L = std::max(1e-4f, len3(pb - pa)); f.current_length_m = L;
    const auto& rheo = get_rheology(f.species_id);
    const float tau = std::max(1e-4f, f.relaxation_s), stretch = std::max(1.0f, L / std::max(f.initial_length_m, 1e-4f));
    f.mid_radius_m = std::max(0.0f, f.initial_mid_radius_m * std::exp(-f.age_s / (3.0f * tau)) / std::sqrt(stretch));

    if (L > f.max_length_m || f.mid_radius_m < kMinMidR || f.age_s > 6.0f * tau) {
      const float v_sat = 0.10f * f.volume_m3;
      const bool emit_sat = (v_sat >= 5e-10f && particles_.size() < config_.max_particles);
      const float v_end = emit_sat ? (0.45f * f.volume_m3) : (0.50f * f.volume_m3);
      deposit_volume_to_anchor(f.anchor_a_kind, f.anchor_a_id, f.anchor_a_vertex, f.anchor_a_pos, v_end, f.species_id);
      deposit_volume_to_anchor(f.anchor_b_kind, f.anchor_b_id, f.anchor_b_vertex, f.anchor_b_pos, v_end, f.species_id);
      if (emit_sat) { const size_t mk = f.nodes.size() / 2u; particles_.push_back(make_p_rec(to_v3(f.nodes[mk]), to_v3(f.node_velocities[mk]), v_sat, rheo, f.species_id)); }
      f.volume_m3 = 0.0f; f.active = false; ++total_filaments_snapped_; continue;
    }

    const size_t nn = f.nodes.size();
    const float rho = std::max(100.0f, rheo.rest_density_kg_m3), cap_t = std::max(0.01f, rheo.surface_tension_n_m) / std::max(f.mid_radius_m, 0.0002f);
    const float sag = clampf((rho * g_mag * L * L) / std::max(1.0f, 8.0f * cap_t + 20.0f * rho * g_mag * L), 0.0f, 0.22f * L);
    const float r_end = std::max(f.mid_radius_m * 1.65f, f.initial_mid_radius_m * 0.85f);
    const float rel = 1.0f - std::exp(-dt * clampf(24.0f / (1.0f + 0.6f * tau), 12.0f, 32.0f));
    const float boas_amp = 0.06f * clamp01((stretch - 2.2f) / 6.0f);
    const float max_step = std::max(0.004f, 4.5f * dt), inv_dt = 1.0f / std::max(dt, 1e-6f);
    f.nodes[0] = f.anchor_a_pos; f.nodes[nn - 1u] = f.anchor_b_pos; f.node_radii_m[0] = f.node_radii_m[nn - 1u] = r_end;
    for (size_t k = 1u; k + 1u < nn; ++k) {
      const float s = static_cast<float>(k) / static_cast<float>(nn - 1u), u = 2.0f * s - 1.0f;
      const V3 prev = to_v3(f.nodes[k]), tgt = pa + (pb - pa) * s + g_hat * (4.0f * s * (1.0f - s) * sag);
      V3 step_v = (tgt - prev) * rel;
      const float sl = len3(step_v);
      if (sl > max_step) step_v = step_v * (max_step / sl);
      const V3 next = prev + step_v;
      f.node_velocities[k] = to_a3(step_v * inv_dt);
      f.nodes[k] = to_a3(next);
      // Hyperbolic waist necking with bounded beads-on-a-string modulation (midpoint stays thinnest).
      const float boas = 1.0f + boas_amp * (u * u) * std::sin(kPi * 3.0f * s) * std::sin(kPi * 3.0f * s);
      f.node_radii_m[k] = std::min(r_end, (f.mid_radius_m + (r_end - f.mid_radius_m) * (u * u) * (u * u)) * boas);
    }
  }
}

BioFluidVolumeStats BioFluidSolver::compute_volume_stats() const noexcept {
  BioFluidVolumeStats st{};
  for (const auto& p : particles_) if (p.active) { st.particles_volume_m3 += p.volume_m3; ++st.active_particle_count; }
  for (const auto& sf : surface_fields_) st.surface_films_volume_m3 += sf.total_volume_m3();
  for (const auto& pd : puddles_) if (pd.active) { st.floor_puddles_volume_m3 += pd.volume_m3; ++st.active_puddle_count; }
  for (const auto& f : filaments_) if (f.active) { st.filaments_volume_m3 += f.volume_m3; ++st.active_filament_count; }
  for (const auto& pr : probes_) if (pr.active) st.probes_volume_m3 += pr.carried_volume_m3;
  st.evaporated_volume_m3 = total_evaporated_volume_m3_; st.absorbed_volume_m3 = total_absorbed_volume_m3_;
  st.total_active_volume_m3 = st.particles_volume_m3 + st.surface_films_volume_m3 + st.floor_puddles_volume_m3 + st.filaments_volume_m3 + st.probes_volume_m3;
  st.total_accounted_volume_m3 = st.total_active_volume_m3 + st.evaporated_volume_m3 + st.absorbed_volume_m3;
  st.total_injected_volume_m3 = total_injected_volume_m3_;
  st.conservation_error_m3 = std::fabs(st.total_accounted_volume_m3 - st.total_injected_volume_m3);
  st.total_overhang_drops = total_overhang_drops_;
  st.total_filaments_spawned = total_filaments_spawned_;
  st.total_filaments_snapped = total_filaments_snapped_;
  return st;
}

BioFluidRenderMesh BioFluidSolver::extract_fluid_geometry() const {
  BioFluidRenderMesh out{};
  struct BeadRef { size_t si; uint32_t vi; };
  std::vector<BeadRef> beads;
  const float b_th = std::max(1e-6f, config_.rivulet_bead_threshold_m);
  for (size_t s = 0u; s < surfaces_.size(); ++s)
    for (size_t v = 0u; v < surface_fields_[s].thickness_m.size(); ++v)
      if (surface_fields_[s].thickness_m[v] >= b_th && surface_fields_[s].species_id[v] != 0u) beads.push_back({s, static_cast<uint32_t>(v)});

  constexpr uint32_t kDR = 5u, kDS = 8u, kDV = 2u + (kDR - 1u) * kDS, kDT = 2u * kDS + (kDR - 2u) * kDS * 2u;
  constexpr uint32_t kPR = 4u, kPS = 18u, kPV = 1u + kPR * kPS, kPT = kPS + (kPR - 1u) * kPS * 2u;
  constexpr uint32_t kFS = 10u, kBS = 8u, kBV = 1u + 2u * kBS, kBT = kBS * 3u;

  std::vector<size_t> drops, puds, fils; std::vector<uint32_t> fv_off, fi_off;
  for (size_t i = 0u; i < particles_.size(); ++i) if (particles_[i].active && particles_[i].volume_m3 > 1e-13f) drops.push_back(i);
  for (size_t i = 0u; i < puddles_.size(); ++i) if (puddles_[i].active && puddles_[i].volume_m3 > 1e-13f) puds.push_back(i);
  uint32_t tv = 0u, ti = 0u;
  const uint32_t dv_b = tv, di_b = ti; tv += static_cast<uint32_t>(drops.size()) * kDV; ti += static_cast<uint32_t>(drops.size()) * kDT * 3u;
  const uint32_t pv_b = tv, pi_b = ti; tv += static_cast<uint32_t>(puds.size()) * kPV; ti += static_cast<uint32_t>(puds.size()) * kPT * 3u;
  for (size_t i = 0u; i < filaments_.size(); ++i) {
    if (!filaments_[i].active || filaments_[i].nodes.size() < 2u || filaments_[i].mid_radius_m <= 1e-6f) continue;
    fils.push_back(i); fv_off.push_back(tv); fi_off.push_back(ti);
    const uint32_t nn = static_cast<uint32_t>(filaments_[i].nodes.size());
    tv += 2u + nn * kFS; ti += (2u * kFS + (nn - 1u) * kFS * 2u) * 3u;
  }
  const uint32_t bv_b = tv, bi_b = ti; tv += static_cast<uint32_t>(beads.size()) * kBV; ti += static_cast<uint32_t>(beads.size()) * kBT * 3u;

  out.positions.resize(tv); out.normals.resize(tv); out.uvs.resize(tv); out.indices.resize(ti);
  out.vertex_species_id.resize(tv); out.vertex_thickness_m.resize(tv); out.vertex_element_kind.resize(tv);
  out.droplet_meshes = static_cast<uint32_t>(drops.size()); out.puddle_meshes = static_cast<uint32_t>(puds.size());
  out.filament_meshes = static_cast<uint32_t>(fils.size()); out.rivulet_bead_meshes = static_cast<uint32_t>(beads.size());

  run_parallel_range(0u, drops.size(), [&](size_t b, size_t e) {
    for (size_t di = b; di < e; ++di) {
      const auto& p = particles_[drops[di]]; const V3 ctr = to_v3(p.position), vel = to_v3(p.velocity);
      const float spd = len3(vel), st = 1.0f + clampf(spd * 0.25f, 0.0f, 0.55f);
      const V3 ax = (spd > 0.05f) ? (vel * (1.0f / spd)) : V3{0.0f, -1.0f, 0.0f};
      V3 ua{}, va{}; ortho_basis(ax, ua, va);
      const float ra = p.radius_m * st, rl = p.radius_m / std::sqrt(st);
      const uint32_t vb = dv_b + static_cast<uint32_t>(di) * kDV;
      uint32_t vc = vb, ic = di_b + static_cast<uint32_t>(di) * kDT * 3u;
      const uint32_t top = vc;
      put_vtx(out, vc, ctr + ax * ra, ax, ax, 0.5f, 0.0f, p.species_id, p.radius_m * 2.0f, BioFluidMeshElementKind::Droplet);
      for (uint32_t r = 1u; r < kDR; ++r) {
        const float phi = kPi * static_cast<float>(r) / kDR, cp = std::cos(phi), sp_f = std::sin(phi);
        const float tap = (cp < 0.0f) ? (1.0f + 0.18f * cp * clamp01(spd * 0.6f)) : 1.0f;
        for (uint32_t s = 0u; s < kDS; ++s) {
          const float th = kTwoPi * static_cast<float>(s) / kDS;
          const V3 rad = ua * std::cos(th) + va * std::sin(th);
          put_vtx(out, vc, ctr + ax * (ra * cp) + rad * (rl * sp_f * tap),
                  ax * (cp / std::max(ra, 1e-5f)) + rad * (sp_f / std::max(rl * tap, 1e-5f)), ax,
                  static_cast<float>(s) / kDS, static_cast<float>(r) / kDR, p.species_id, p.radius_m * 2.0f, BioFluidMeshElementKind::Droplet);
        }
      }
      const uint32_t bot = vc;
      put_vtx(out, vc, ctr + neg3(ax) * ra, neg3(ax), neg3(ax), 0.5f, 1.0f, p.species_id, p.radius_m * 2.0f, BioFluidMeshElementKind::Droplet);
      put_fan(out, ic, top, vb + 1u, kDS, false);
      for (uint32_t r = 0u; r + 2u < kDR; ++r) put_quads(out, ic, vb + 1u + r * kDS, vb + 1u + (r + 1u) * kDS, kDS, false);
      put_fan(out, ic, bot, vb + 1u + (kDR - 2u) * kDS, kDS, true);
    }
  }, 16u);

  run_parallel_range(0u, puds.size(), [&](size_t b, size_t e) {
    static constexpr float kRU[kPR] = {0.35f, 0.68f, 0.90f, 1.00f};
    for (size_t pi = b; pi < e; ++pi) {
      const auto& pd = puddles_[puds[pi]]; const float R = std::max(0.001f, pd.radius_m), H = clampf(pd.height_m, 0.0001f, 0.015f);
      const uint32_t vb = pv_b + static_cast<uint32_t>(pi) * kPV;
      uint32_t vc = vb, ic = pi_b + static_cast<uint32_t>(pi) * kPT * 3u;
      const uint32_t ctr = vc;
      put_vtx(out, vc, {pd.center[0], pd.center[1] + H, pd.center[2]}, {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, 0.5f, 0.5f, pd.species_id, H, BioFluidMeshElementKind::FloorPuddle);
      for (uint32_t r = 0u; r < kPR; ++r) {
        const float u = kRU[r], u4 = (u * u) * (u * u), hr = (r + 1u == kPR) ? 0.0f : (H * std::pow(1.0f - u4, 0.55f));
        const float sl = (r + 1u == kPR) ? 1.6f : (2.2f * H * (u * u * u) / (R * std::pow(std::max(1e-4f, 1.0f - u4), 0.45f)));
        for (uint32_t s = 0u; s < kPS; ++s) {
          const float th = kTwoPi * static_cast<float>(s) / kPS, cs = std::cos(th), sn = std::sin(th);
          put_vtx(out, vc, {pd.center[0] + R * u * cs, pd.center[1] + hr, pd.center[2] + R * u * sn},
                  {cs * sl, 1.0f, sn * sl}, {0.0f, 1.0f, 0.0f}, 0.5f + 0.5f * u * cs, 0.5f + 0.5f * u * sn, pd.species_id, hr, BioFluidMeshElementKind::FloorPuddle);
        }
      }
      put_fan(out, ic, ctr, vb + 1u, kPS, true);
      for (uint32_t r = 0u; r + 1u < kPR; ++r) put_quads(out, ic, vb + 1u + r * kPS, vb + 1u + (r + 1u) * kPS, kPS, true);
    }
  }, 8u);

  run_parallel_range(0u, fils.size(), [&](size_t b, size_t e) {
    for (size_t fi = b; fi < e; ++fi) {
      const auto& f = filaments_[fils[fi]]; const uint32_t nn = static_cast<uint32_t>(f.nodes.size()), vb = fv_off[fi];
      uint32_t vc = vb, ic = fi_off[fi];
      V3 pt = safe_norm3(to_v3(f.nodes[1]) - to_v3(f.nodes[0]), {0.0f, -1.0f, 0.0f}), fn{}, fb{};
      ortho_basis(pt, fn, fb);
      const uint32_t ca = vc;
      put_vtx(out, vc, to_v3(f.nodes[0]), neg3(pt), neg3(pt), 0.5f, 0.0f, f.species_id, f.node_radii_m[0] * 2.0f, BioFluidMeshElementKind::Filament);
      for (uint32_t k = 0u; k < nn; ++k) {
        const V3 pk = to_v3(f.nodes[k]);
        const V3 tg = (k == 0u) ? safe_norm3(to_v3(f.nodes[1]) - pk, pt)
                    : (k + 1u == nn) ? safe_norm3(pk - to_v3(f.nodes[k - 1u]), pt)
                                     : safe_norm3(to_v3(f.nodes[k + 1u]) - to_v3(f.nodes[k - 1u]), pt);
        fn = safe_norm3(fn - tg * dot3(fn, tg), fb); fb = safe_norm3(cross3(tg, fn), fb); pt = tg;
        const float rk = std::max(0.00003f, f.node_radii_m[k]);
        for (uint32_t s = 0u; s < kFS; ++s) {
          const float th = kTwoPi * static_cast<float>(s) / kFS;
          const V3 rad = fn * std::cos(th) + fb * std::sin(th);
          put_vtx(out, vc, pk + rad * rk, rad, fn, static_cast<float>(s) / kFS, static_cast<float>(k) / (nn - 1u),
                  f.species_id, rk * 2.0f, BioFluidMeshElementKind::Filament);
        }
      }
      const uint32_t cb = vc;
      put_vtx(out, vc, to_v3(f.nodes[nn - 1u]), pt, pt, 0.5f, 1.0f, f.species_id, f.node_radii_m[nn - 1u] * 2.0f, BioFluidMeshElementKind::Filament);
      put_fan(out, ic, ca, vb + 1u, kFS, true);
      for (uint32_t k = 0u; k + 1u < nn; ++k) put_quads(out, ic, vb + 1u + k * kFS, vb + 1u + (k + 1u) * kFS, kFS, true);
      put_fan(out, ic, cb, vb + 1u + (nn - 1u) * kFS, kFS, false);
    }
  }, 4u);

  run_parallel_range(0u, beads.size(), [&](size_t b, size_t e) {
    for (size_t bi = b; bi < e; ++bi) {
      const auto& ref = beads[bi]; const auto& mesh = surfaces_[ref.si]; const auto& fld = surface_fields_[ref.si];
      const V3 bp = to_v3(mesh.positions[ref.vi]), sn = safe_norm3(to_v3(mesh.normals[ref.vi]), {0.0f, 1.0f, 0.0f});
      const V3 rv = to_v3(fld.rivulet_velocity[ref.vi]); const float rspd = len3(rv);
      V3 ft{}, fb{};
      if (rspd > 0.01f) { ft = safe_norm3(rv - sn * dot3(rv, sn), {1.0f, 0.0f, 0.0f}); fb = safe_norm3(cross3(sn, ft), {0.0f, 0.0f, 1.0f}); }
      else ortho_basis(sn, ft, fb);
      const float h = clampf(fld.thickness_m[ref.vi], 0.0001f, 0.008f), rb = clampf(std::sqrt(fld.vertex_area_m2[ref.vi] / kPi) * 0.65f, 0.0008f, 0.008f);
      const float el = 1.0f + clampf(rspd * 1.2f, 0.0f, 0.65f), rf = rb * el, rc = rb / std::sqrt(el);
      const uint32_t sp = fld.species_id[ref.vi], vb = bv_b + static_cast<uint32_t>(bi) * kBV;
      uint32_t vc = vb, ic = bi_b + static_cast<uint32_t>(bi) * kBT * 3u;
      const uint32_t apex = vc;
      put_vtx(out, vc, bp + sn * h, sn, sn, 0.5f, 0.5f, sp, h, BioFluidMeshElementKind::RivuletBead);
      for (uint32_t ring = 0u; ring < 2u; ++ring) {
        const float u = (ring == 0u) ? 0.60f : 1.0f, hr = (ring == 0u) ? (h * 0.68f) : 0.0f, tlt = (ring == 0u) ? 0.45f : 1.15f;
        for (uint32_t s = 0u; s < kBS; ++s) {
          const float th = kTwoPi * static_cast<float>(s) / kBS;
          const V3 off = ft * (rf * u * std::cos(th)) + fb * (rc * u * std::sin(th));
          put_vtx(out, vc, bp + off + sn * hr, sn + safe_norm3(off, ft) * tlt, sn,
                  0.5f + 0.5f * u * std::cos(th), 0.5f + 0.5f * u * std::sin(th), sp, hr, BioFluidMeshElementKind::RivuletBead);
        }
      }
      put_fan(out, ic, apex, vb + 1u, kBS, false);
      put_quads(out, ic, vb + 1u, vb + 1u + kBS, kBS, false);
    }
  }, 32u);

  return out;
}

}  // namespace bs::physics
