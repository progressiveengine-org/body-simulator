// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/envelope_atlas.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <vector>

#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__)
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#define BS_ATLAS_HAS_PREAD 1
#else
#define BS_ATLAS_HAS_PREAD 0
#endif

#include "core/parallel_for.h"

namespace bs::anatomy {

namespace {

std::mutex g_env_mutex;
std::string g_env_hint_dir;

bool read_bytes_mem(const uint8_t*& ptr, const uint8_t* end, void* dst, size_t n) noexcept {
  if (static_cast<size_t>(end - ptr) < n) return false;
  if (n > 0u) std::memcpy(dst, ptr, n);
  ptr += n;
  return true;
}

template <typename T>
bool read_pod_mem(const uint8_t*& ptr, const uint8_t* end, T& out) noexcept {
  return read_bytes_mem(ptr, end, &out, sizeof(T));
}

bool read_bytes_stream(std::ifstream& in, void* dst, size_t n) {
  if (n == 0u) return true;
  in.read(static_cast<char*>(dst), static_cast<std::streamsize>(n));
  return static_cast<bool>(in);
}

template <typename T>
bool read_pod_stream(std::ifstream& in, T& out) {
  return read_bytes_stream(in, &out, sizeof(T));
}

bool read_string_stream(std::ifstream& in, std::string& out) {
  uint16_t len = 0u;
  if (!read_pod_stream(in, len)) return false;
  out.resize(len);
  if (len == 0u) return true;
  return read_bytes_stream(in, out.data(), len);
}

#if BS_ATLAS_HAS_PREAD
struct FdGuard {
  int fd = -1;
  ~FdGuard() {
    if (fd >= 0) ::close(fd);
  }
};

bool pread_all(int fd, void* dst, size_t n, size_t off) noexcept {
  auto* p = static_cast<uint8_t*>(dst);
  size_t done = 0u;
  while (done < n) {
    const ssize_t r = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (r == 0) return false;
    done += static_cast<size_t>(r);
  }
  return true;
}
#endif

}  // namespace

bool EnvelopeAtlas::load(const std::string& path) {
  num_verts_ = 0u;
  num_tris_ = 0u;
  attribution_.clear();
  scale_lean_f = 0.0f;
  scale_heavy_f = 0.0f;
  scale_lean_m = 0.0f;
  scale_heavy_m = 0.0f;
  d_lean_f.clear();
  d_heavy_f.clear();
  d_lean_m.clear();
  d_heavy_m.clear();

  bool is_v2 = false;
  uint32_t nv = 0u;
  uint32_t nt = 0u;
  size_t payload_file_off = 0u;
  size_t file_size = 0u;

#if BS_ATLAS_HAS_PREAD
  FdGuard fdg{::open(path.c_str(), O_RDONLY)};
  bool use_pread = false;
  if (fdg.fd >= 0) {
    struct stat st{};
    if (::fstat(fdg.fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
      file_size = static_cast<size_t>(st.st_size);
      use_pread = true;
    }
  }
  if (use_pread) {
    std::array<uint8_t, 512u> hdr_buf{};
    const size_t hdr_read = std::min(hdr_buf.size(), file_size);
    if (!pread_all(fdg.fd, hdr_buf.data(), hdr_read, 0u)) return false;

    const uint8_t* ptr = hdr_buf.data();
    const uint8_t* const end = hdr_buf.data() + hdr_read;
    char magic[8]{};
    if (!read_bytes_mem(ptr, end, magic, 8u)) return false;
    const bool is_v1 = (std::memcmp(magic, "BENV0001", 8u) == 0);
    is_v2 = (std::memcmp(magic, "BENV0002", 8u) == 0);
    if (!is_v1 && !is_v2) return false;

    uint32_t version = 0u;
    if (!read_pod_mem(ptr, end, version)) return false;
    if (is_v1 && version != 1u) return false;
    if (is_v2 && version != 2u) return false;
    if (!read_pod_mem(ptr, end, ref_female_height_m) || !read_pod_mem(ptr, end, ref_male_height_m) ||
        !read_pod_mem(ptr, end, ref_age_young) || !read_pod_mem(ptr, end, ref_age_old)) {
      return false;
    }
    uint16_t alen = 0u;
    if (!read_pod_mem(ptr, end, alen)) return false;
    size_t cur_off = static_cast<size_t>(ptr - hdr_buf.data());
    const size_t tail_hdr_bytes = is_v2 ? 32u : 16u;
    if (cur_off + static_cast<size_t>(alen) + tail_hdr_bytes > file_size) return false;
    attribution_.resize(alen);
    if (alen > 0u) {
      if (cur_off + alen <= hdr_read) {
        std::memcpy(attribution_.data(), hdr_buf.data() + cur_off, alen);
      } else if (!pread_all(fdg.fd, attribution_.data(), alen, cur_off)) {
        return false;
      }
    }
    cur_off += alen;

    std::array<uint8_t, 32u> tail_hdr{};
    if (cur_off + tail_hdr_bytes <= hdr_read) {
      std::memcpy(tail_hdr.data(), hdr_buf.data() + cur_off, tail_hdr_bytes);
    } else if (!pread_all(fdg.fd, tail_hdr.data(), tail_hdr_bytes, cur_off)) {
      return false;
    }
    const uint8_t* tp = tail_hdr.data();
    const uint8_t* const te = tail_hdr.data() + tail_hdr_bytes;
    if (!read_pod_mem(tp, te, nv) || !read_pod_mem(tp, te, nt)) return false;
    if (nv < 100u || nv > 200000u || nt < 100u || nt > 400000u) return false;
    if (!read_pod_mem(tp, te, scale_male) || !read_pod_mem(tp, te, scale_age)) return false;
    if (is_v2) {
      if (!read_pod_mem(tp, te, scale_lean_f) || !read_pod_mem(tp, te, scale_heavy_f) ||
          !read_pod_mem(tp, te, scale_lean_m) || !read_pod_mem(tp, te, scale_heavy_m)) {
        return false;
      }
    }
    payload_file_off = cur_off + tail_hdr_bytes;
  }
#endif

  std::unique_ptr<uint8_t[]> raw_payload;

#if BS_ATLAS_HAS_PREAD
  if (!use_pread)
#endif
  {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return false;
    char magic[8]{};
    if (!read_bytes_stream(in, magic, 8u)) return false;
    const bool is_v1 = (std::memcmp(magic, "BENV0001", 8u) == 0);
    is_v2 = (std::memcmp(magic, "BENV0002", 8u) == 0);
    if (!is_v1 && !is_v2) return false;

    uint32_t version = 0u;
    if (!read_pod_stream(in, version)) return false;
    if (is_v1 && version != 1u) return false;
    if (is_v2 && version != 2u) return false;
    if (!read_pod_stream(in, ref_female_height_m) || !read_pod_stream(in, ref_male_height_m) ||
        !read_pod_stream(in, ref_age_young) || !read_pod_stream(in, ref_age_old)) {
      return false;
    }
    if (!read_string_stream(in, attribution_)) return false;
    if (!read_pod_stream(in, nv) || !read_pod_stream(in, nt)) return false;
    if (nv < 100u || nv > 200000u || nt < 100u || nt > 400000u) return false;
    if (!read_pod_stream(in, scale_male) || !read_pod_stream(in, scale_age)) return false;
    if (is_v2) {
      if (!read_pod_stream(in, scale_lean_f) || !read_pod_stream(in, scale_heavy_f) ||
          !read_pod_stream(in, scale_lean_m) || !read_pod_stream(in, scale_heavy_m)) {
        return false;
      }
    }
    const size_t nvs_f = static_cast<size_t>(nv);
    const size_t nts_f = static_cast<size_t>(nt);
    const size_t total_bytes = nvs_f * 3u * sizeof(float) +
                               (is_v2 ? 6u : 2u) * (nvs_f * 3u * sizeof(int16_t)) +
                               7u * nvs_f + nvs_f * 2u + nts_f * 3u * sizeof(uint32_t);
    raw_payload.reset(new uint8_t[total_bytes]);
    if (!read_bytes_stream(in, raw_payload.get(), total_bytes)) return false;
    payload_file_off = 0u;
    file_size = total_bytes;
  }

  const size_t nvs = static_cast<size_t>(nv);
  const size_t nts = static_cast<size_t>(nt);
  const size_t b_pos = nvs * 3u * sizeof(float);
  const size_t b_i16 = nvs * 3u * sizeof(int16_t);
  const size_t b_u8 = nvs;
  const size_t b_oct = nvs * 2u;
  const size_t b_idx = nts * 3u * sizeof(uint32_t);

  std::array<size_t, 16u> offs{};
  size_t cur = payload_file_off;
  offs[0] = cur; cur += b_pos;
  offs[1] = cur; cur += b_i16;
  offs[2] = cur; cur += b_i16;
  if (is_v2) {
    offs[3] = cur; cur += b_i16;
    offs[4] = cur; cur += b_i16;
    offs[5] = cur; cur += b_i16;
    offs[6] = cur; cur += b_i16;
  }
  offs[7] = cur; cur += b_u8;
  offs[8] = cur; cur += b_u8;
  offs[9] = cur; cur += b_u8;
  offs[10] = cur; cur += b_u8;
  offs[11] = cur; cur += b_u8;
  offs[12] = cur; cur += b_u8;
  offs[13] = cur; cur += b_u8;
  offs[14] = cur; cur += b_oct;
  offs[15] = cur; cur += b_idx;
  if (cur > file_size) return false;

  // Parallel direct read / unpack across balanced disjoint tasks ordered largest-first:
  // v2: 9 tasks (indices, pos_female, 6 delta arrays, grouped byte+oct arrays); v1: 5 tasks.
  const size_t total_payload_bytes = cur - payload_file_off;
  constexpr size_t kParallelPayloadThreshold = 512u * 1024u;
  static constexpr std::array<uint8_t, 9u> kTasksV2 = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u};
  static constexpr std::array<uint8_t, 5u> kTasksV1 = {0u, 1u, 2u, 3u, 8u};
  const uint8_t* const tasks = is_v2 ? kTasksV2.data() : kTasksV1.data();
  const size_t n_tasks = is_v2 ? kTasksV2.size() : kTasksV1.size();

  std::atomic<bool> ok{true};
  auto load_vec = [&](auto& vec, size_t count, size_t off) {
    vec.resize(count);
    if (count == 0u) return;
    const size_t nbytes = count * sizeof(vec[0]);
#if BS_ATLAS_HAS_PREAD
    if (use_pread) {
      if (!pread_all(fdg.fd, vec.data(), nbytes, off)) ok.store(false, std::memory_order_relaxed);
      return;
    }
#endif
    std::memcpy(vec.data(), raw_payload.get() + off, nbytes);
  };

  auto run_task = [&](size_t ti) {
    switch (tasks[ti]) {
      case 0u: load_vec(indices, nts * 3u, offs[15]); break;
      case 1u: load_vec(pos_female, nvs * 3u, offs[0]); break;
      case 2u: load_vec(d_male, nvs * 3u, offs[1]); break;
      case 3u: load_vec(d_age, nvs * 3u, offs[2]); break;
      case 4u: load_vec(d_lean_f, nvs * 3u, offs[3]); break;
      case 5u: load_vec(d_heavy_f, nvs * 3u, offs[4]); break;
      case 6u: load_vec(d_lean_m, nvs * 3u, offs[5]); break;
      case 7u: load_vec(d_heavy_m, nvs * 3u, offs[6]); break;
      case 8u:
        load_vec(joint_id_a, nvs, offs[7]);
        load_vec(joint_id_b, nvs, offs[8]);
        load_vec(joint_w_a, nvs, offs[9]);
        load_vec(part_region, nvs, offs[10]);
        load_vec(sat_region_id, nvs, offs[11]);
        load_vec(landmark_thin, nvs, offs[12]);
        load_vec(crease_tether, nvs, offs[13]);
        load_vec(fiber_oct, nvs * 2u, offs[14]);
        break;
      default: break;
    }
  };

  if (total_payload_bytes >= kParallelPayloadThreshold && bs::default_num_threads() > 1u) {
    bs::parallel_for(0u, n_tasks, run_task, 1u);
  } else {
    for (size_t ti = 0u; ti < n_tasks; ++ti) run_task(ti);
  }

  if (!ok.load(std::memory_order_acquire)) return false;
  num_verts_ = nv;
  num_tris_ = nt;
  return true;
}

void EnvelopeAtlas::register_search_dir_from_file(const std::string& sibling_file_path) {
  std::lock_guard<std::mutex> lock(g_env_mutex);
  std::error_code ec;
  const std::filesystem::path p(sibling_file_path);
  if (p.has_parent_path()) {
    const auto parent = p.parent_path();
    if (std::filesystem::exists(parent / "bs_envelope_atlas.bin", ec)) {
      g_env_hint_dir = parent.string();
    } else if (parent.has_parent_path() &&
               std::filesystem::exists(parent.parent_path() / "bodyparts3d" / "bs_envelope_atlas.bin", ec)) {
      g_env_hint_dir = (parent.parent_path() / "bodyparts3d").string();
    }
  }
}

const EnvelopeAtlas* EnvelopeAtlas::global() {
  static std::once_flag once_flag;
  static EnvelopeAtlas atlas;
  static bool loaded = false;

  std::call_once(once_flag, []() {
    std::vector<std::string> candidates;
    {
      std::lock_guard<std::mutex> lock(g_env_mutex);
      if (!g_env_hint_dir.empty()) {
        candidates.push_back((std::filesystem::path(g_env_hint_dir) / "bs_envelope_atlas.bin").string());
      }
    }
    candidates.push_back("vault_staging/bodyparts3d/bs_envelope_atlas.bin");
    candidates.push_back("../vault_staging/bodyparts3d/bs_envelope_atlas.bin");
    candidates.push_back("../../vault_staging/bodyparts3d/bs_envelope_atlas.bin");
    candidates.push_back("vault_staging/openskeleton/bs_envelope_atlas.bin");
    candidates.push_back("../vault_staging/openskeleton/bs_envelope_atlas.bin");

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
