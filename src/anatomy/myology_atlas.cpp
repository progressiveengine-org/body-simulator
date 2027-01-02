// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/myology_atlas.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "core/parallel_for.h"

namespace bs::anatomy {

namespace {

std::mutex g_myo_mutex;
std::string g_hint_dir;

struct Vec3f {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

inline Vec3f operator+(const Vec3f& a, const Vec3f& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3f operator-(const Vec3f& a, const Vec3f& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3f operator*(const Vec3f& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const Vec3f& a, const Vec3f& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3f cross3(const Vec3f& a, const Vec3f& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(const Vec3f& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline Vec3f norm3(const Vec3f& a, const Vec3f& fb = {0.0f, 1.0f, 0.0f}) noexcept {
  const float l = len3(a);
  return (l > 1e-7f) ? (a * (1.0f / l)) : fb;
}
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : std::clamp((x - e0) / d, 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

template <typename T>
bool read_pod_buf(const uint8_t*& ptr, const uint8_t* end, T& out) noexcept {
  if (static_cast<size_t>(end - ptr) < sizeof(T)) return false;
  std::memcpy(&out, ptr, sizeof(T));
  ptr += sizeof(T);
  return true;
}

bool read_string_buf(const uint8_t*& ptr, const uint8_t* end, std::string& out) {
  uint16_t len = 0u;
  if (!read_pod_buf(ptr, end, len)) return false;
  if (static_cast<size_t>(end - ptr) < static_cast<size_t>(len)) return false;
  out.assign(reinterpret_cast<const char*>(ptr), static_cast<size_t>(len));
  ptr += len;
  return true;
}

struct StructureSlice {
  size_t payload_offset = 0u;
};

/// Deterministic per-structure validation, fiber-tangent fairing, smooth fiber-aligned MTJ shading
/// metadata (`mat_id` [50..98]), and sculptural muscle-belly fiber sheen/AO modulation (`ao`).
void polish_myology_structure(MyologyAtlasStructure& s, uint32_t version) {
  const size_t nv = static_cast<size_t>(s.num_verts);
  const size_t nt = static_cast<size_t>(s.num_tris);
  if (nv < 3u || nt == 0u) return;

  // 1. Sanitize non-finite coordinates & out-of-bounds triangle indices
  Vec3f bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f};
  for (size_t i = 0u; i < nv; ++i) {
    float& x = s.pos_female[i * 3u + 0u];
    float& y = s.pos_female[i * 3u + 1u];
    float& z = s.pos_female[i * 3u + 2u];
    if (!std::isfinite(x)) x = 0.0f;
    if (!std::isfinite(y)) y = 0.0f;
    if (!std::isfinite(z)) z = 0.0f;
    bmin.x = std::min(bmin.x, x); bmax.x = std::max(bmax.x, x);
    bmin.y = std::min(bmin.y, y); bmax.y = std::max(bmax.y, y);
    bmin.z = std::min(bmin.z, z); bmax.z = std::max(bmax.z, z);
  }
  for (uint32_t& idx : s.indices) {
    if (idx >= s.num_verts) idx = 0u;
  }

  // 2. Build compact CSR vertex adjacency + area-weighted smooth vertex normals
  std::vector<uint32_t> adj_off(nv + 1u, 0u);
  std::vector<Vec3f> nrm(nv, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = s.indices[t * 3u + 0u];
    const uint32_t b = s.indices[t * 3u + 1u];
    const uint32_t c = s.indices[t * 3u + 2u];
    adj_off[a + 1u] += 2u;
    adj_off[b + 1u] += 2u;
    adj_off[c + 1u] += 2u;
    const Vec3f pa{s.pos_female[a * 3u], s.pos_female[a * 3u + 1u], s.pos_female[a * 3u + 2u]};
    const Vec3f pb{s.pos_female[b * 3u], s.pos_female[b * 3u + 1u], s.pos_female[b * 3u + 2u]};
    const Vec3f pc{s.pos_female[c * 3u], s.pos_female[c * 3u + 1u], s.pos_female[c * 3u + 2u]};
    const Vec3f fn = cross3(pb - pa, pc - pa);
    nrm[a] = nrm[a] + fn;
    nrm[b] = nrm[b] + fn;
    nrm[c] = nrm[c] + fn;
  }
  for (size_t i = 0u; i < nv; ++i) {
    adj_off[i + 1u] += adj_off[i];
    nrm[i] = norm3(nrm[i]);
  }
  std::vector<uint32_t> adj_nbr(adj_off[nv], 0u);
  std::vector<uint32_t> wp = adj_off;
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = s.indices[t * 3u + 0u];
    const uint32_t b = s.indices[t * 3u + 1u];
    const uint32_t c = s.indices[t * 3u + 2u];
    adj_nbr[wp[a]++] = b; adj_nbr[wp[a]++] = c;
    adj_nbr[wp[b]++] = a; adj_nbr[wp[b]++] = c;
    adj_nbr[wp[c]++] = a; adj_nbr[wp[c]++] = b;
  }

  // 3. Tangent-plane coherent muscle fiber directions (eliminates anisotropic GGX specular pinching)
  const Vec3f sp = bmax - bmin;
  const Vec3f fallback_axis = (sp.y >= sp.x && sp.y >= sp.z)
                                  ? Vec3f{0.0f, 1.0f, 0.0f}
                                  : ((sp.x >= sp.z) ? Vec3f{1.0f, 0.0f, 0.0f} : Vec3f{0.0f, 0.0f, 1.0f});
  std::vector<Vec3f> fdir(nv, fallback_axis);
  const bool has_v3_fib = (version >= 3u && s.fiber_oct.size() == nv * 2u);
  for (size_t i = 0u; i < nv; ++i) {
    Vec3f f = fallback_axis;
    if (has_v3_fib) {
      const auto df = decode_oct_fiber_i8(s.fiber_oct[i * 2u], s.fiber_oct[i * 2u + 1u]);
      f = {df[0], df[1], df[2]};
    }
    const Vec3f proj = f - nrm[i] * dot3(f, nrm[i]);
    const Vec3f alt = (std::fabs(nrm[i].y) < 0.85f) ? Vec3f{0.0f, 1.0f, 0.0f} : Vec3f{1.0f, 0.0f, 0.0f};
    fdir[i] = (len3(proj) > 1e-4f) ? norm3(proj) : norm3(alt - nrm[i] * dot3(alt, nrm[i]));
  }
  if (s.fiber_oct.size() != nv * 2u) s.fiber_oct.resize(nv * 2u);
  std::vector<Vec3f> fdir_sm(nv);
  for (size_t i = 0u; i < nv; ++i) {
    const uint32_t beg = adj_off[i], end = adj_off[i + 1u];
    Vec3f acc = fdir[i] * 0.68f;
    if (end > beg) {
      Vec3f nb_sum{};
      for (uint32_t k = beg; k < end; ++k) {
        const Vec3f& fn = fdir[adj_nbr[k]];
        const float sgn = (dot3(fdir[i], fn) >= 0.0f) ? 1.0f : -1.0f;
        nb_sum = nb_sum + fn * sgn;
      }
      acc = acc + norm3(nb_sum, fdir[i]) * 0.32f;
    }
    const Vec3f proj = acc - nrm[i] * dot3(acc, nrm[i]);
    fdir_sm[i] = norm3(proj, fdir[i]);
    const auto enc = encode_oct_fiber_i8(fdir_sm[i].x, fdir_sm[i].y, fdir_sm[i].z);
    s.fiber_oct[i * 2u + 0u] = enc[0];
    s.fiber_oct[i * 2u + 1u] = enc[1];
  }

  // 4. Smooth fiber-aligned Musculotendinous Junction (MTJ) feathering (`mat_id` in [50..98]):
  //    Eliminates jagged 50<->98 polygon cliffs while strictly preserving the `<72` belly vs
  //    `>=72` tendon enthesis classification used by cortical clearance & fatigue audits!
  if (s.is_aponeurosis == 0u && s.mat_id.size() == nv) {
    const std::vector<uint8_t> orig_mat = s.mat_id;
    std::vector<float> mtj(nv, 50.0f);
    for (size_t i = 0u; i < nv; ++i) mtj[i] = static_cast<float>(orig_mat[i]);
    std::vector<float> nxt(nv, 50.0f);

    for (int pass = 0; pass < 2; ++pass) {
      for (size_t i = 0u; i < nv; ++i) {
        const uint8_t om = orig_mat[i];
        if (om < 50u || om > 98u) { nxt[i] = mtj[i]; continue; }
        const uint32_t beg = adj_off[i], end = adj_off[i + 1u];
        if (beg == end) { nxt[i] = mtj[i]; continue; }

        bool near_mtj = (mtj[i] > 50.5f && mtj[i] < 97.5f);
        bool all_pure_tip = (om == 98u);
        const Vec3f pi{s.pos_female[i * 3u], s.pos_female[i * 3u + 1u], s.pos_female[i * 3u + 2u]};
        float wsum = 0.0f;
        float vsum = 0.0f;
        for (uint32_t k = beg; k < end; ++k) {
          const uint32_t nb = adj_nbr[k];
          const uint8_t nm = orig_mat[nb];
          if (nm < 50u || nm > 98u) continue;
          if (std::fabs(mtj[nb] - mtj[i]) >= 5.0f) near_mtj = true;
          if (nm < 90u) all_pure_tip = false;
          const Vec3f pn{s.pos_female[nb * 3u], s.pos_female[nb * 3u + 1u], s.pos_female[nb * 3u + 2u]};
          const Vec3f ed = norm3(pn - pi, fdir_sm[i]);
          // Weight smoothing along muscle fiber axis so crimson fascicle tongues feather cleanly into tendon!
          const float align = std::fabs(dot3(ed, fdir_sm[i]));
          const float w = 0.45f + 0.95f * align;
          vsum += mtj[nb] * w;
          wsum += w;
        }
        if (!near_mtj || wsum < 1e-5f) {
          nxt[i] = mtj[i];
          continue;
        }
        float sm = 0.40f * mtj[i] + 0.60f * (vsum / wsum);
        if (om < 72u) {
          sm = std::clamp(sm, 50.0f, 71.0f);
        } else {
          sm = std::clamp(sm, all_pure_tip ? 94.0f : 72.0f, 98.0f);
        }
        nxt[i] = sm;
      }
      mtj.swap(nxt);
    }
    for (size_t i = 0u; i < nv; ++i) {
      if (orig_mat[i] >= 50u && orig_mat[i] <= 98u) {
        s.mat_id[i] = static_cast<uint8_t>(std::clamp(std::lround(mtj[i]), 50L, 98L));
      }
    }
  }

  // 5. Sculptural Muscle-Belly Fiber Sheen & AO Modulation (`s.ao`):
  //    Lifts exposed convex belly crowns for rich anisotropic epimysial sheen and restores luminous
  //    champagne-ivory collagen reflectance on tendons/aponeuroses while keeping intermuscular clefts crisp.
  if (s.ao.size() == nv && s.d_bulge.size() == nv * 3u) {
    float max_bulge = 0.002f;
    std::vector<float> bmag(nv, 0.0f);
    for (size_t i = 0u; i < nv; ++i) {
      const float bx = static_cast<float>(s.d_bulge[i * 3u + 0u]) * s.scale_bulge;
      const float by = static_cast<float>(s.d_bulge[i * 3u + 1u]) * s.scale_bulge;
      const float bz = static_cast<float>(s.d_bulge[i * 3u + 2u]) * s.scale_bulge;
      const float bm = std::sqrt(bx * bx + by * by + bz * bz);
      bmag[i] = bm;
      if (bm > max_bulge) max_bulge = bm;
    }
    const float inv_max_b = 1.0f / max_bulge;
    std::vector<float> ao_f(nv, 0.75f);
    for (size_t i = 0u; i < nv; ++i) {
      const float a0 = static_cast<float>(s.ao[i]) / 255.0f;
      const float bulge01 = std::clamp(bmag[i] * inv_max_b, 0.0f, 1.0f);
      float conv = 0.0f;
      const uint32_t beg = adj_off[i], end = adj_off[i + 1u];
      if (end > beg) {
        Vec3f avg{};
        for (uint32_t k = beg; k < end; ++k) {
          const uint32_t nb = adj_nbr[k];
          avg.x += s.pos_female[nb * 3u + 0u];
          avg.y += s.pos_female[nb * 3u + 1u];
          avg.z += s.pos_female[nb * 3u + 2u];
        }
        const float inv_deg = 1.0f / static_cast<float>(end - beg);
        const Vec3f pi{s.pos_female[i * 3u], s.pos_female[i * 3u + 1u], s.pos_female[i * 3u + 2u]};
        const Vec3f lap = pi - avg * inv_deg;
        conv = std::clamp(dot3(lap, nrm[i]) / 0.0032f, -1.0f, 1.0f);
      }

      const uint8_t vm = (s.mat_id.size() == nv) ? s.mat_id[i] : 50u;
      const float tend01 = (s.is_aponeurosis != 0u || vm == static_cast<uint8_t>(BoneMaterialKind::DeepFasciaAponeurosis))
                               ? 1.0f
                               : ((vm >= 50u && vm <= 98u) ? (static_cast<float>(vm - 50u) / 48.0f) : 0.0f);

      // Preserve deep oxblood crevice contrast without crushing to pitch black (<0.30)
      float a_mod = 0.28f + 0.72f * std::pow(std::clamp(a0, 0.0f, 1.0f), 0.86f);
      const float exposed = smoothstep01(0.32f, 0.80f, a0);
      // Sculptural belly-crown highlight + subtle concave cleft darkening for dissection-atlas relief
      a_mod += (1.0f - tend01) * (0.105f * bulge01 * exposed + 0.048f * std::max(0.0f, conv) -
                                  0.036f * std::max(0.0f, -conv));
      // Clean luminous collagen reflectance on tendons & aponeurotic sheets
      if (tend01 > 0.05f) {
        const float a_tend = std::max(a_mod, 0.56f + 0.39f * a0 + 0.03f * std::max(0.0f, conv));
        a_mod = a_mod + (a_tend - a_mod) * smoothstep01(0.05f, 0.85f, tend01);
      }
      ao_f[i] = std::clamp(a_mod, 0.28f, 0.99f);
    }

    // One gentle fairing pass eliminates isolated dark single-vertex pole specks
    for (size_t i = 0u; i < nv; ++i) {
      const uint32_t beg = adj_off[i], end = adj_off[i + 1u];
      float a_out = ao_f[i];
      if (end > beg) {
        float sum = 0.0f;
        for (uint32_t k = beg; k < end; ++k) sum += ao_f[adj_nbr[k]];
        const float mean_nb = sum / static_cast<float>(end - beg);
        a_out = 0.74f * ao_f[i] + 0.26f * mean_nb;
      }
      s.ao[i] = static_cast<uint8_t>(std::clamp(std::lround(a_out * 255.0f), 72L, 252L));
    }
  }
}

}  // namespace

bool MyologyAtlas::load(const std::string& path) {
  structures_.clear();
  attribution_.clear();

  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in.is_open()) return false;
  const std::streamsize sz = in.tellg();
  if (sz < 34) return false;
  in.seekg(0, std::ios::beg);
  std::vector<uint8_t> raw(static_cast<size_t>(sz));
  if (!in.read(reinterpret_cast<char*>(raw.data()), sz)) return false;

  const uint8_t* ptr = raw.data();
  const uint8_t* end = raw.data() + raw.size();
  if (static_cast<size_t>(end - ptr) < 8u || std::memcmp(ptr, "BMYO0001", 8u) != 0) return false;
  ptr += 8u;

  uint32_t version = 0u;
  uint32_t count = 0u;
  if (!read_pod_buf(ptr, end, version) || (version != 1u && version != 2u && version != 3u)) return false;
  if (!read_pod_buf(ptr, end, count) || count == 0u || count > 2048u) return false;

  if (!read_pod_buf(ptr, end, ref_female_height_m)) return false;
  if (!read_pod_buf(ptr, end, ref_male_height_m)) return false;
  if (!read_pod_buf(ptr, end, ref_age_young)) return false;
  if (!read_pod_buf(ptr, end, ref_age_old)) return false;
  if (!read_string_buf(ptr, end, attribution_)) return false;

  structures_.resize(count);
  std::vector<StructureSlice> slices(count);
  for (uint32_t i = 0u; i < count; ++i) {
    MyologyAtlasStructure& s = structures_[i];
    if (!read_string_buf(ptr, end, s.fj_id)) return false;
    if (!read_string_buf(ptr, end, s.fma_id)) return false;
    if (!read_string_buf(ptr, end, s.name)) return false;
    if (!read_pod_buf(ptr, end, s.region_id)) return false;
    if (!read_pod_buf(ptr, end, s.side)) return false;
    if (!read_pod_buf(ptr, end, s.is_aponeurosis)) return false;
    if (!read_pod_buf(ptr, end, s.pad_)) return false;

    if (!read_pod_buf(ptr, end, s.scale_male)) return false;
    if (!read_pod_buf(ptr, end, s.scale_age)) return false;
    if (!read_pod_buf(ptr, end, s.scale_bulge)) return false;
    if (!read_pod_buf(ptr, end, s.volume_cm3_f)) return false;
    if (!read_pod_buf(ptr, end, s.pcsa_cm2_f)) return false;
    if (!read_pod_buf(ptr, end, s.rest_length_mm)) return false;

    if (!read_pod_buf(ptr, end, s.num_verts) || !read_pod_buf(ptr, end, s.num_tris)) return false;
    if (s.num_verts < 3u || s.num_verts > 200000u || s.num_tris < 1u || s.num_tris > 400000u) return false;

    const size_t nv = static_cast<size_t>(s.num_verts);
    const size_t nt = static_cast<size_t>(s.num_tris);
    size_t payload_bytes = nv * 3u * sizeof(float) + nv * 3u * sizeof(int16_t) * 3u + nv * 3u + nt * 3u * sizeof(uint32_t);
    if (version >= 2u) payload_bytes += nv * 2u;
    if (version >= 3u) payload_bytes += nv * 2u;
    if (static_cast<size_t>(end - ptr) < payload_bytes) {
      structures_.clear();
      return false;
    }
    slices[i].payload_offset = static_cast<size_t>(ptr - raw.data());
    ptr += payload_bytes;
  }

  // Parallel per-structure decode, mesh validation, fiber-tangent coherence, smooth MTJ & AO modulation
  bs::parallel_for(
      0u, static_cast<size_t>(count),
      [&](size_t si) {
        MyologyAtlasStructure& s = structures_[si];
        const size_t nv = static_cast<size_t>(s.num_verts);
        const size_t nt = static_cast<size_t>(s.num_tris);
        const uint8_t* p = raw.data() + slices[si].payload_offset;

        auto copy_vec = [&](auto& dst, size_t n_elem) {
          dst.resize(n_elem);
          const size_t nb = n_elem * sizeof(dst[0]);
          if (nb > 0u) {
            std::memcpy(dst.data(), p, nb);
            p += nb;
          }
        };

        copy_vec(s.pos_female, nv * 3u);
        copy_vec(s.d_male, nv * 3u);
        copy_vec(s.d_age, nv * 3u);
        copy_vec(s.d_bulge, nv * 3u);
        copy_vec(s.mat_id, nv);
        copy_vec(s.ao, nv);
        copy_vec(s.joint_id, nv);
        if (version >= 2u) {
          copy_vec(s.joint_id_b, nv);
          copy_vec(s.joint_w_a, nv);
        } else {
          s.joint_id_b = s.joint_id;
          s.joint_w_a.assign(nv, 255u);
        }
        if (version >= 3u) {
          copy_vec(s.fiber_oct, nv * 2u);
        }
        copy_vec(s.indices, nt * 3u);

        polish_myology_structure(s, version);
      },
      1u);

  return !structures_.empty();
}

void MyologyAtlas::register_search_dir_from_file(const std::string& sibling_file_path) {
  std::lock_guard<std::mutex> lock(g_myo_mutex);
  std::error_code ec;
  const std::filesystem::path p(sibling_file_path);
  if (p.has_parent_path()) {
    const auto parent = p.parent_path();
    if (std::filesystem::exists(parent / "bs_myology_atlas.bin", ec)) {
      g_hint_dir = parent.string();
    } else if (parent.has_parent_path() &&
               std::filesystem::exists(parent.parent_path() / "bodyparts3d" / "bs_myology_atlas.bin", ec)) {
      g_hint_dir = (parent.parent_path() / "bodyparts3d").string();
    }
  }
}

const MyologyAtlas* MyologyAtlas::global() {
  static std::once_flag once_flag;
  static MyologyAtlas atlas;
  static bool loaded = false;

  std::call_once(once_flag, []() {
    std::vector<std::string> candidates;
    {
      std::lock_guard<std::mutex> lock(g_myo_mutex);
      if (!g_hint_dir.empty()) {
        candidates.push_back((std::filesystem::path(g_hint_dir) / "bs_myology_atlas.bin").string());
      }
    }
    candidates.push_back("vault_staging/bodyparts3d/bs_myology_atlas.bin");
    candidates.push_back("../vault_staging/bodyparts3d/bs_myology_atlas.bin");
    candidates.push_back("../../vault_staging/bodyparts3d/bs_myology_atlas.bin");
    candidates.push_back("vault_staging/openskeleton/bs_myology_atlas.bin");
    candidates.push_back("../vault_staging/openskeleton/bs_myology_atlas.bin");

    std::error_code ec;
    for (const auto& c : candidates) {
      if (std::filesystem::exists(c, ec) && atlas.load(c)) {
        loaded = true;
        break;
      }
    }
  });

  return loaded ? &atlas : nullptr;
}

}  // namespace bs::anatomy
