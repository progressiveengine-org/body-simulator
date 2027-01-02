// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/organ_atlas.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "core/parallel_for.h"

namespace bs::anatomy {

namespace {

std::mutex g_organ_mutex;
std::string g_organ_hint_dir;

struct MappedOrBufferedFile {
  const uint8_t* data = nullptr;
  size_t size = 0u;
#if defined(__unix__) || defined(__APPLE__)
  void* mapped = nullptr;
  int fd = -1;
#endif
  std::unique_ptr<uint8_t[]> buf;

  bool open_file(const std::string& path) {
#if defined(__unix__) || defined(__APPLE__)
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd >= 0) {
      struct stat st{};
      if (::fstat(fd, &st) == 0 && st.st_size >= 32) {
        size = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p != MAP_FAILED) {
          mapped = p;
          data = static_cast<const uint8_t*>(p);
          return true;
        }
      }
      ::close(fd);
      fd = -1;
    }
#endif
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) return false;
    const std::streamsize sz = in.tellg();
    if (sz < 32) return false;
    in.seekg(0, std::ios::beg);
    size = static_cast<size_t>(sz);
    buf = std::make_unique<uint8_t[]>(size);
    if (!in.read(reinterpret_cast<char*>(buf.get()), sz)) {
      buf.reset();
      size = 0u;
      return false;
    }
    data = buf.get();
    return true;
  }

  ~MappedOrBufferedFile() {
#if defined(__unix__) || defined(__APPLE__)
    if (mapped != nullptr) ::munmap(mapped, size);
    if (fd >= 0) ::close(fd);
#endif
  }
};

template <typename T>
bool read_pod_buf(const uint8_t*& ptr, const uint8_t* end, T& out) noexcept {
  if (static_cast<size_t>(end - ptr) < sizeof(T)) return false;
  std::memcpy(&out, ptr, sizeof(T));
  ptr += sizeof(T);
  return true;
}

bool read_bytes_buf(const uint8_t*& ptr, const uint8_t* end, void* dst, size_t n) noexcept {
  if (n == 0u) return true;
  if (static_cast<size_t>(end - ptr) < n) return false;
  std::memcpy(dst, ptr, n);
  ptr += n;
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

}  // namespace

bool OrganAtlas::load(const std::string& path) {
  structures_.clear();
  attribution_.clear();

  MappedOrBufferedFile file;
  if (!file.open_file(path)) return false;

  const uint8_t* ptr = file.data;
  const uint8_t* end = file.data + file.size;
  if (static_cast<size_t>(end - ptr) < 8u || std::memcmp(ptr, "BORG0001", 8u) != 0) return false;
  ptr += 8u;

  uint32_t version = 0u;
  uint32_t count = 0u;
  if (!read_pod_buf(ptr, end, version) || (version != 1u && version != 2u)) return false;
  if (!read_pod_buf(ptr, end, count) || count == 0u || count > 2048u) return false;

  if (!read_pod_buf(ptr, end, ref_female_height_m)) return false;
  if (!read_pod_buf(ptr, end, ref_male_height_m)) return false;
  if (!read_pod_buf(ptr, end, ref_age_young)) return false;
  if (!read_pod_buf(ptr, end, ref_age_old)) return false;
  if (version >= 2u) {
    if (!read_bytes_buf(ptr, end, ref_med_f23, sizeof(ref_med_f23))) return false;
    if (!read_bytes_buf(ptr, end, ref_med_m25, sizeof(ref_med_m25))) return false;
    if (!read_bytes_buf(ptr, end, ref_med_f85, sizeof(ref_med_f85))) return false;
  }
  if (!read_string_buf(ptr, end, attribution_)) return false;

  // Pass 1: parse metadata headers and record exact per-organ payload byte offsets.
  structures_.resize(count);
  std::vector<size_t> payload_offsets(count, 0u);
  auto fail_clear = [&]() -> bool {
    structures_.clear();
    attribution_.clear();
    return false;
  };
  for (uint32_t i = 0u; i < count; ++i) {
    OrganAtlasStructure& s = structures_[i];
    if (!read_string_buf(ptr, end, s.fj_id)) return fail_clear();
    if (!read_string_buf(ptr, end, s.fma_id)) return fail_clear();
    if (!read_string_buf(ptr, end, s.name)) return fail_clear();
    if (!read_pod_buf(ptr, end, s.wave_id)) return fail_clear();
    if (!read_pod_buf(ptr, end, s.role_id)) return fail_clear();
    if (!read_pod_buf(ptr, end, s.material_kind)) return fail_clear();
    if (!read_pod_buf(ptr, end, s.side)) return fail_clear();

    if (!read_pod_buf(ptr, end, s.scale_male)) return fail_clear();
    if (!read_pod_buf(ptr, end, s.scale_age)) return fail_clear();
    if (!read_pod_buf(ptr, end, s.scale_cycle)) return fail_clear();
    if (!read_pod_buf(ptr, end, s.hounsfield_units)) return fail_clear();
    if (!read_pod_buf(ptr, end, s.volume_cm3_f)) return fail_clear();

    if (!read_pod_buf(ptr, end, s.num_verts) || !read_pod_buf(ptr, end, s.num_tris)) return fail_clear();
    if (s.num_verts < 3u || s.num_verts > 250000u || s.num_tris < 1u || s.num_tris > 500000u) return fail_clear();

    const size_t nv = static_cast<size_t>(s.num_verts);
    const size_t nt = static_cast<size_t>(s.num_tris);
    const size_t payload_bytes =
        nv * 3u * sizeof(float) + nv * 3u * sizeof(int16_t) * 3u + nv * 5u + nt * 3u * sizeof(uint32_t);
    if (static_cast<size_t>(end - ptr) < payload_bytes) return fail_clear();
    payload_offsets[i] = static_cast<size_t>(ptr - file.data);
    ptr += payload_bytes;
  }

  // Pass 2: deterministic parallel per-organ binary payload decode directly from zero-copy mapping.
  bs::parallel_for(
      0u, static_cast<size_t>(count),
      [&](size_t si) {
        OrganAtlasStructure& s = structures_[si];
        const size_t nv = static_cast<size_t>(s.num_verts);
        const size_t nt = static_cast<size_t>(s.num_tris);
        const uint8_t* p = file.data + payload_offsets[si];

        auto copy_pod_vec = [&](auto& dst, size_t n_elem) {
          dst.resize(n_elem);
          const size_t nb = n_elem * sizeof(dst[0]);
          if (nb > 0u) {
            std::memcpy(dst.data(), p, nb);
            p += nb;
          }
        };
        auto copy_u8_vec = [&](std::vector<uint8_t>& dst, size_t n_elem) {
          dst.assign(p, p + n_elem);
          p += n_elem;
        };

        copy_pod_vec(s.pos_female, nv * 3u);
        copy_pod_vec(s.d_male, nv * 3u);
        copy_pod_vec(s.d_age, nv * 3u);
        copy_pod_vec(s.d_cycle, nv * 3u);
        copy_u8_vec(s.mat_id, nv);
        copy_u8_vec(s.ao, nv);
        copy_u8_vec(s.joint_id, nv);
        copy_u8_vec(s.joint_id_b, nv);
        copy_u8_vec(s.joint_w_a, nv);
        copy_pod_vec(s.indices, nt * 3u);
      },
      4u);

  return !structures_.empty();
}

void OrganAtlas::register_search_dir_from_file(const std::string& sibling_file_path) {
  std::lock_guard<std::mutex> lock(g_organ_mutex);
  std::error_code ec;
  const std::filesystem::path p(sibling_file_path);
  if (p.has_parent_path()) {
    const auto parent = p.parent_path();
    if (std::filesystem::exists(parent / "bs_organ_atlas.bin", ec)) {
      g_organ_hint_dir = parent.string();
    } else if (parent.has_parent_path() &&
               std::filesystem::exists(parent.parent_path() / "bodyparts3d" / "bs_organ_atlas.bin", ec)) {
      g_organ_hint_dir = (parent.parent_path() / "bodyparts3d").string();
    }
  }
}

const OrganAtlas* OrganAtlas::global() {
  static std::once_flag once_flag;
  static OrganAtlas atlas;
  static bool loaded = false;

  std::call_once(once_flag, []() {
    std::vector<std::string> candidates;
    {
      std::lock_guard<std::mutex> lock(g_organ_mutex);
      if (!g_organ_hint_dir.empty()) {
        candidates.push_back((std::filesystem::path(g_organ_hint_dir) / "bs_organ_atlas.bin").string());
      }
    }
    candidates.push_back("vault_staging/bodyparts3d/bs_organ_atlas.bin");
    candidates.push_back("../vault_staging/bodyparts3d/bs_organ_atlas.bin");
    candidates.push_back("../../vault_staging/bodyparts3d/bs_organ_atlas.bin");
    candidates.push_back("vault_staging/openskeleton/bs_organ_atlas.bin");
    candidates.push_back("../vault_staging/openskeleton/bs_organ_atlas.bin");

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
