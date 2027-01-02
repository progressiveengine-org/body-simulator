// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/dental_atlas.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <vector>

#include "core/parallel_for.h"

namespace bs::anatomy {

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct Vec3d {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

inline Vec3d operator+(const Vec3d& a, const Vec3d& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3d operator-(const Vec3d& a, const Vec3d& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3d operator*(const Vec3d& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const Vec3d& a, const Vec3d& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3d cross3(const Vec3d& a, const Vec3d& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(const Vec3d& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline Vec3d norm3(const Vec3d& a, const Vec3d& fb = {0.0f, 0.0f, 1.0f}) noexcept {
  const float l = len3(a);
  return (l > 1e-7f) ? (a * (1.0f / l)) : fb;
}
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : std::clamp((x - e0) / d, 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

template <typename T>
bool read_val(const uint8_t*& ptr, const uint8_t* end, T& out) noexcept {
  if (static_cast<size_t>(end - ptr) < sizeof(T)) return false;
  std::memcpy(&out, ptr, sizeof(T));
  ptr += sizeof(T);
  return true;
}

std::mutex& atlas_mutex() {
  static std::mutex m;
  return m;
}

std::vector<std::string>& extra_search_dirs() {
  static std::vector<std::string> dirs;
  return dirs;
}

DentalAtlas& singleton_atlas() {
  static DentalAtlas inst;
  return inst;
}

struct ToothSlice {
  uint32_t c_nv = 0u;
  uint32_t c_nt = 0u;
  uint32_t r_nv = 0u;
  uint32_t r_nt = 0u;
  size_t payload_offset = 0u;
};

/// Deterministic per-tooth anatomical refinement:
///   1) Anterior labial developmental lobes, subtle horizontal perikymata micro-relief & youthful
///      3-lobe incisal mamelon scallops (`u > 0.86`, automatically flattened by clinical attrition
///      when `age >= 65` in `dental_alveolar.cpp` while remaining pristine on 22y young adults).
///   2) Calibrated 3-zone enamel translucency & dentin chroma gradient (`crown_ao`): parabolic
///      gingival zenith & scalloped interdental papilla embrasure shadows -> natural Vita A1..A3
///      arch chroma (bright central incisors -> warmer canines) -> opalescent incisal halo.
void polish_dental_tooth(DentalAtlasTooth& td) {
  const size_t c_nv = td.crown_pos.size() / 3u;
  const size_t c_nt = td.crown_idx.size() / 3u;
  if (c_nv < 3u || c_nt == 0u) return;

  for (float& v : td.crown_pos) {
    if (!std::isfinite(v)) v = 0.0f;
  }
  for (uint32_t& idx : td.crown_idx) {
    if (idx >= static_cast<uint32_t>(c_nv)) idx = 0u;
  }

  const Vec3d cej{td.cej_ctr[0], td.cej_ctr[1], td.cej_ctr[2]};
  const Vec3d lab = norm3({td.lab_dir[0], 0.0f, td.lab_dir[2]}, {0.0f, 0.0f, 1.0f});
  const Vec3d md_dir = norm3({-lab.z, 0.0f, lab.x}, {1.0f, 0.0f, 0.0f});
  const float dir_crown = (td.is_upper != 0u) ? -1.0f : 1.0f;
  const float md_span = std::max(td.md_half, 0.0022f);
  const float side_f = (td.side >= 0) ? 1.0f : -1.0f;
  const int ti = static_cast<int>(td.ti_1to8);

  // Smooth vertex normals for exact labial / interproximal / gingival orientation weights
  std::vector<Vec3d> cnrm(c_nv, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t < c_nt; ++t) {
    const uint32_t a = td.crown_idx[t * 3u + 0u];
    const uint32_t b = td.crown_idx[t * 3u + 1u];
    const uint32_t c = td.crown_idx[t * 3u + 2u];
    const Vec3d pa{td.crown_pos[a * 3u], td.crown_pos[a * 3u + 1u], td.crown_pos[a * 3u + 2u]};
    const Vec3d pb{td.crown_pos[b * 3u], td.crown_pos[b * 3u + 1u], td.crown_pos[b * 3u + 2u]};
    const Vec3d pc{td.crown_pos[c * 3u], td.crown_pos[c * 3u + 1u], td.crown_pos[c * 3u + 2u]};
    const Vec3d fn = cross3(pb - pa, pc - pa);
    cnrm[a] = cnrm[a] + fn;
    cnrm[b] = cnrm[b] + fn;
    cnrm[c] = cnrm[c] + fn;
  }
  for (size_t i = 0u; i < c_nv; ++i) cnrm[i] = norm3(cnrm[i], lab);

  const bool has_u = (td.crown_u.size() == c_nv);
  const bool has_ao = (td.crown_ao.size() == c_nv);
  const bool is_anterior = (ti >= 1 && ti <= 3);
  const bool is_incisor = (ti == 1 || ti == 2);

  for (size_t i = 0u; i < c_nv; ++i) {
    Vec3d p{td.crown_pos[i * 3u + 0u], td.crown_pos[i * 3u + 1u], td.crown_pos[i * 3u + 2u]};
    const Vec3d rel = p - cej;
    const float u = has_u ? (static_cast<float>(td.crown_u[i]) / 255.0f)
                          : std::clamp((rel.y * dir_crown) / std::max(td.crown_h, 0.0055f), 0.0f, 1.0f);
    const float s_md = std::clamp(dot3(rel, md_dir) / md_span, -1.15f, 1.15f);
    const float abs_md = std::min(1.0f, std::fabs(s_md));
    const float lab_dot = dot3(cnrm[i], lab);
    const float lab_w = smoothstep01(0.14f, 0.72f, lab_dot);
    const float prox_w = smoothstep01(0.32f, 0.85f, std::fabs(dot3(cnrm[i], md_dir)));

    // 1. Subtle natural anterior labial perikymata, developmental lobes & youthful mamelons
    if (is_anterior) {
      const float body_env = std::sin(std::clamp(u, 0.0f, 1.0f) * kPi);
      float d_lab = 0.0f;
      if (is_incisor) {
        // Twin mesial/distal vertical developmental depressions framing 3 anatomical labial lobes
        const float dep_m = std::exp(-std::pow((s_md - 0.42f) / 0.22f, 2.0f));
        const float dep_d = std::exp(-std::pow((s_md + 0.42f) / 0.22f, 2.0f));
        d_lab -= 0.000042f * (dep_m + dep_d) * body_env * lab_w;
      } else {
        // Canine labial ridge crest running cervico-incisally slightly mesial to crown midline
        const float ridge = std::exp(-std::pow((s_md - (-0.08f * side_f)) / 0.34f, 2.0f));
        d_lab += 0.000052f * ridge * body_env * lab_w;
      }
      // Fine horizontal labial perikymata imbrication micro-relief (0.024 mm -> catches photographic glints)
      const float pk_env = smoothstep01(0.14f, 0.30f, u) * (1.0f - smoothstep01(0.76f, 0.92f, u)) * lab_w;
      d_lab += 0.000024f * std::sin(u * 13.0f * kPi) * pk_env;

      p = p + lab * d_lab;

      // Delicate 3-lobe youthful incisal mamelon scallops strictly inside top 0.85 mm (`u > 0.86`)
      if (is_incisor && u > 0.85f) {
        const float mam_env = smoothstep01(0.86f, 0.98f, u) * (1.0f - smoothstep01(0.76f, 0.98f, abs_md));
        const float mam_wave = std::cos(s_md * 2.5f * kPi);
        p.y += dir_crown * (0.000072f * mam_wave * mam_env);
      }

      td.crown_pos[i * 3u + 0u] = p.x;
      td.crown_pos[i * 3u + 1u] = p.y;
      td.crown_pos[i * 3u + 2u] = p.z;
    }

    // 2. Calibrated 3-zone enamel translucency & crisp scalloped interdental papilla AO (`crown_ao`)
    if (has_ao) {
      const float raw_ao = static_cast<float>(td.crown_ao[i]) / 255.0f;

      // Distally offset parabolic gingival zenith + elevated coronal interdental papilla triangles
      const float zenith_shift = (ti == 1 || ti == 3) ? (0.12f * side_f) : 0.0f;
      const float md_zen = std::min(1.0f, std::fabs(s_md - zenith_shift));
      const float u_papilla = 0.085f + 0.195f * std::pow(md_zen, 1.72f);
      const float ging_w = 1.0f - smoothstep01(u_papilla - 0.045f, u_papilla + 0.135f, u);
      const float embr_w = smoothstep01(0.56f, 0.96f, abs_md) *
                           (1.0f - smoothstep01(0.20f, 0.78f, u)) * (0.42f + 0.58f * prox_w);

      // Prosthodontic arch shade progression encoded cleanly in the enamel body band [0.77..0.84]:
      // central incisors brightest (A1) -> lateral incisors subtly softer -> canines richer warm chroma (A2.5/A3)
      float body_ao = 0.800f;
      if (ti == 1) body_ao = (td.is_upper != 0u) ? 0.836f : 0.822f;
      else if (ti == 2) body_ao = (td.is_upper != 0u) ? 0.818f : 0.810f;
      else if (ti == 3) body_ao = 0.778f;
      else if (ti <= 5) body_ao = 0.804f;
      else body_ao = 0.784f;

      // Cervical scalloped gingival warmth + crisp interdental papilla crevice shadow
      float target_ao = body_ao - 0.255f * ging_w - 0.145f * embr_w;

      // Anterior translucent incisal edge halo (`u > 0.74`) wrapped gently around developmental mamelons
      if (is_anterior) {
        const float inc_lo = (ti == 3) ? 0.79f : 0.73f;
        const float inc_t = smoothstep01(inc_lo, 0.98f, u);
        const float mam_halo = is_incisor ? (0.014f * std::cos(s_md * 2.5f * kPi) * (1.0f - 0.6f * abs_md)) : 0.0f;
        const float inc_peak = (ti == 3) ? 0.948f : 0.986f;
        target_ao = target_ao + (inc_peak - target_ao + mam_halo) * inc_t;
        // Subtle labial perikymata specular-depth modulation on mid-crown
        target_ao += 0.008f * std::sin(u * 13.0f * kPi) * lab_w * smoothstep01(0.18f, 0.36f, u) *
                     (1.0f - smoothstep01(0.74f, 0.90f, u));
      } else {
        // Posterior buccal cusps brighten cleanly at cusp tips while retaining deep occlusal fissure shading
        target_ao += 0.115f * smoothstep01(0.74f, 0.98f, u) * std::max(0.25f, lab_w);
      }

      const float blend_t = is_anterior ? (0.76f + 0.10f * lab_w) : 0.66f;
      const float final_ao = std::clamp(target_ao * blend_t + raw_ao * (1.0f - blend_t), 0.36f, 0.992f);
      td.crown_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(final_ao * 255.0f), 92L, 253L));
    }
  }

  // 3. Sanitize roots and grade cervical-to-apical cementum/dentin AO cleanly
  const size_t r_nv = td.root_pos.size() / 3u;
  for (float& v : td.root_pos) {
    if (!std::isfinite(v)) v = 0.0f;
  }
  for (uint32_t& idx : td.root_idx) {
    if (idx >= static_cast<uint32_t>(r_nv)) idx = 0u;
  }
  if (td.root_ao.size() == r_nv && r_nv > 0u) {
    const float dir_root = -dir_crown;
    const float rh = std::max(td.root_h, 0.008f);
    for (size_t i = 0u; i < r_nv; ++i) {
      const float h_ap = std::clamp(((td.root_pos[i * 3u + 1u] - cej.y) * dir_root) / rh, 0.0f, 1.0f);
      const float r_raw = static_cast<float>(td.root_ao[i]) / 255.0f;
      const float r_tgt = 0.80f - 0.18f * h_ap;
      const float r_fin = std::clamp(0.55f * r_tgt + 0.45f * r_raw, 0.48f, 0.92f);
      td.root_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(r_fin * 255.0f), 122L, 235L));
    }
  }
}

}  // namespace

bool DentalAtlas::load(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return false;
  const std::streamsize sz = f.tellg();
  if (sz < 44) return false;
  f.seekg(0, std::ios::beg);
  std::vector<uint8_t> raw(static_cast<size_t>(sz));
  if (!f.read(reinterpret_cast<char*>(raw.data()), sz)) return false;

  const uint8_t* ptr = raw.data();
  const uint8_t* end = raw.data() + raw.size();
  if (std::memcmp(ptr, "BDNT0001", 8) != 0) return false;
  ptr += 8;

  uint32_t num_teeth = 0u;
  if (!read_val(ptr, end, num_teeth) || num_teeth != 32u) return false;

  float hdr_f[8]{};
  for (float& v : hdr_f) {
    if (!read_val(ptr, end, v)) return false;
  }
  arch_cx = hdr_f[0];
  upper_cej_y = hdr_f[1];
  lower_cej_y = hdr_f[2];
  occl_mid_y = hdr_f[3];
  upper_front_z = hdr_f[4];
  lower_front_z = hdr_f[5];
  arch_half_w_u = hdr_f[6];
  arch_half_w_l = hdr_f[7];

  std::vector<DentalAtlasTooth> loaded(num_teeth);
  std::vector<ToothSlice> slices(num_teeth);
  for (uint32_t t = 0u; t < num_teeth; ++t) {
    DentalAtlasTooth& td = loaded[t];
    if (!read_val(ptr, end, td.fdi) || !read_val(ptr, end, td.is_upper) ||
        !read_val(ptr, end, td.ti_1to8) || !read_val(ptr, end, td.side)) {
      return false;
    }
    for (float& c : td.cej_ctr) if (!read_val(ptr, end, c)) return false;
    for (float& c : td.lab_dir) if (!read_val(ptr, end, c)) return false;
    if (!read_val(ptr, end, td.md_half) || !read_val(ptr, end, td.bl_half) ||
        !read_val(ptr, end, td.crown_h) || !read_val(ptr, end, td.root_h)) {
      return false;
    }
    ToothSlice& sl = slices[t];
    if (!read_val(ptr, end, sl.c_nv) || !read_val(ptr, end, sl.c_nt) ||
        !read_val(ptr, end, sl.r_nv) || !read_val(ptr, end, sl.r_nt)) {
      return false;
    }
    const size_t c_pos_bytes = static_cast<size_t>(sl.c_nv) * 3u * sizeof(float);
    const size_t c_ao_bytes  = static_cast<size_t>(sl.c_nv);
    const size_t c_u_bytes   = static_cast<size_t>(sl.c_nv);
    const size_t c_idx_bytes = static_cast<size_t>(sl.c_nt) * 3u * sizeof(uint32_t);
    const size_t r_pos_bytes = static_cast<size_t>(sl.r_nv) * 3u * sizeof(float);
    const size_t r_ao_bytes  = static_cast<size_t>(sl.r_nv);
    const size_t r_idx_bytes = static_cast<size_t>(sl.r_nt) * 3u * sizeof(uint32_t);
    const size_t need = c_pos_bytes + c_ao_bytes + c_u_bytes + c_idx_bytes + r_pos_bytes + r_ao_bytes + r_idx_bytes;
    if (static_cast<size_t>(end - ptr) < need) return false;
    sl.payload_offset = static_cast<size_t>(ptr - raw.data());
    ptr += need;
  }

  // Deterministic parallel decode & anatomical enamel/gingival-scallop polishing across all 32 teeth
  bs::parallel_for(
      0u, static_cast<size_t>(num_teeth),
      [&](size_t t) {
        DentalAtlasTooth& td = loaded[t];
        const ToothSlice& sl = slices[t];
        const uint8_t* p = raw.data() + sl.payload_offset;

        const size_t c_pos_bytes = static_cast<size_t>(sl.c_nv) * 3u * sizeof(float);
        const size_t c_ao_bytes  = static_cast<size_t>(sl.c_nv);
        const size_t c_u_bytes   = static_cast<size_t>(sl.c_nv);
        const size_t c_idx_bytes = static_cast<size_t>(sl.c_nt) * 3u * sizeof(uint32_t);
        const size_t r_pos_bytes = static_cast<size_t>(sl.r_nv) * 3u * sizeof(float);
        const size_t r_ao_bytes  = static_cast<size_t>(sl.r_nv);
        const size_t r_idx_bytes = static_cast<size_t>(sl.r_nt) * 3u * sizeof(uint32_t);

        td.crown_pos.resize(static_cast<size_t>(sl.c_nv) * 3u);
        std::memcpy(td.crown_pos.data(), p, c_pos_bytes); p += c_pos_bytes;
        td.crown_ao.resize(sl.c_nv);
        std::memcpy(td.crown_ao.data(), p, c_ao_bytes); p += c_ao_bytes;
        td.crown_u.resize(sl.c_nv);
        std::memcpy(td.crown_u.data(), p, c_u_bytes); p += c_u_bytes;
        td.crown_idx.resize(static_cast<size_t>(sl.c_nt) * 3u);
        std::memcpy(td.crown_idx.data(), p, c_idx_bytes); p += c_idx_bytes;

        td.root_pos.resize(static_cast<size_t>(sl.r_nv) * 3u);
        std::memcpy(td.root_pos.data(), p, r_pos_bytes); p += r_pos_bytes;
        td.root_ao.resize(sl.r_nv);
        std::memcpy(td.root_ao.data(), p, r_ao_bytes); p += r_ao_bytes;
        td.root_idx.resize(static_cast<size_t>(sl.r_nt) * 3u);
        std::memcpy(td.root_idx.data(), p, r_idx_bytes);

        polish_dental_tooth(td);
      },
      1u);

  teeth_ = std::move(loaded);
  return teeth_.size() == 32u;
}

const DentalAtlasTooth* DentalAtlas::find_by_fdi(uint8_t fdi) const noexcept {
  for (const auto& t : teeth_) {
    if (t.fdi == fdi) return &t;
  }
  return nullptr;
}

void DentalAtlas::register_search_dir_from_file(const std::string& sibling_file_path) {
  std::lock_guard<std::mutex> lk(atlas_mutex());
  const std::filesystem::path p(sibling_file_path);
  if (p.has_parent_path()) {
    const std::string dir = p.parent_path().string();
    auto& dirs = extra_search_dirs();
    for (const auto& d : dirs) {
      if (d == dir) return;
    }
    dirs.push_back(dir);
  }
}

const DentalAtlas* DentalAtlas::global() {
  std::lock_guard<std::mutex> lk(atlas_mutex());
  auto& inst = singleton_atlas();
  if (inst.is_loaded()) return &inst;

  std::vector<std::string> candidates;
  for (const auto& d : extra_search_dirs()) {
    candidates.push_back(d + "/bs_dental_atlas.bin");
  }
  candidates.push_back("vault_staging/openskeleton/bs_dental_atlas.bin");
  candidates.push_back("../vault_staging/openskeleton/bs_dental_atlas.bin");
  candidates.push_back("../../vault_staging/openskeleton/bs_dental_atlas.bin");

  for (const auto& c : candidates) {
    if (std::filesystem::exists(c) && inst.load(c)) {
      return &inst;
    }
  }
  return nullptr;
}

}  // namespace bs::anatomy
