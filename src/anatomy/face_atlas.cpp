// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/face_atlas.h"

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

std::mutex g_face_dir_mtx;
std::vector<std::string> g_face_search_dirs;

bool read_bytes_mem(const uint8_t*& ptr, const uint8_t* end, void* dst, size_t n) noexcept {
  if (static_cast<size_t>(end - ptr) < n) return false;
  if (n > 0u) std::memcpy(dst, ptr, n);
  ptr += n;
  return true;
}

template <typename T>
bool read_pod_mem(const uint8_t*& ptr, const uint8_t* end, T& dst) noexcept {
  return read_bytes_mem(ptr, end, &dst, sizeof(T));
}

bool read_landmarks_mem(const uint8_t*& ptr, const uint8_t* end, FaceAtlasLandmarks& lm) noexcept {
  return read_pod_mem(ptr, end, lm.eye_l) && read_pod_mem(ptr, end, lm.eye_r) &&
         read_pod_mem(ptr, end, lm.nose_tip) && read_pod_mem(ptr, end, lm.mouth_ctr) &&
         read_pod_mem(ptr, end, lm.chin_pt);
}

template <typename T>
bool read_pod_stream(std::ifstream& in, T& dst) {
  return static_cast<bool>(in.read(reinterpret_cast<char*>(&dst), sizeof(T)));
}

bool read_landmarks_stream(std::ifstream& in, FaceAtlasLandmarks& lm) {
  return read_pod_stream(in, lm.eye_l) && read_pod_stream(in, lm.eye_r) &&
         read_pod_stream(in, lm.nose_tip) && read_pod_stream(in, lm.mouth_ctr) &&
         read_pod_stream(in, lm.chin_pt);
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

bool FaceAtlas::load(const std::string& path) {
  num_verts_ = 0u;
  num_tris_ = 0u;
  attribution_.clear();

  uint32_t nv_u32 = 0u;
  uint32_t nt_u32 = 0u;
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
    if (!read_bytes_mem(ptr, end, magic, 8u) || std::memcmp(magic, "BFAC0001", 8u) != 0) return false;

    uint32_t ver = 0u;
    if (!read_pod_mem(ptr, end, ver) || ver != 1u) return false;
    if (!read_pod_mem(ptr, end, ref_female_height_m) || !read_pod_mem(ptr, end, ref_male_height_m) ||
        !read_pod_mem(ptr, end, ref_age_young) || !read_pod_mem(ptr, end, ref_age_old)) {
      return false;
    }
    uint16_t alen = 0u;
    if (!read_pod_mem(ptr, end, alen)) return false;
    size_t cur_off = static_cast<size_t>(ptr - hdr_buf.data());
    constexpr size_t kTailHdrBytes = 16u + 3u * 5u * 3u * sizeof(float);
    if (cur_off + static_cast<size_t>(alen) + kTailHdrBytes > file_size) return false;
    attribution_.resize(alen);
    if (alen > 0u) {
      if (cur_off + alen <= hdr_read) {
        std::memcpy(attribution_.data(), hdr_buf.data() + cur_off, alen);
      } else if (!pread_all(fdg.fd, attribution_.data(), alen, cur_off)) {
        return false;
      }
    }
    cur_off += alen;

    std::array<uint8_t, kTailHdrBytes> tail_hdr{};
    if (cur_off + kTailHdrBytes <= hdr_read) {
      std::memcpy(tail_hdr.data(), hdr_buf.data() + cur_off, kTailHdrBytes);
    } else if (!pread_all(fdg.fd, tail_hdr.data(), kTailHdrBytes, cur_off)) {
      return false;
    }
    const uint8_t* tp = tail_hdr.data();
    const uint8_t* const te = tail_hdr.data() + kTailHdrBytes;
    if (!read_pod_mem(tp, te, nv_u32) || !read_pod_mem(tp, te, nt_u32) ||
        !read_pod_mem(tp, te, scale_male) || !read_pod_mem(tp, te, scale_age)) {
      return false;
    }
    if (nv_u32 < 100u || nv_u32 > 250000u || nt_u32 < 100u || nt_u32 > 500000u) return false;
    if (!read_landmarks_mem(tp, te, lm_female) || !read_landmarks_mem(tp, te, lm_male) ||
        !read_landmarks_mem(tp, te, lm_aged)) {
      return false;
    }
    payload_file_off = cur_off + kTailHdrBytes;
  }
#endif

  std::unique_ptr<uint8_t[]> raw_payload;
#if BS_ATLAS_HAS_PREAD
  if (!use_pread)
#endif
  {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    char magic[8]{};
    if (!in.read(magic, 8) || std::memcmp(magic, "BFAC0001", 8) != 0) return false;
    uint32_t ver = 0u;
    if (!read_pod_stream(in, ver) || ver != 1u) return false;
    if (!read_pod_stream(in, ref_female_height_m) || !read_pod_stream(in, ref_male_height_m) ||
        !read_pod_stream(in, ref_age_young) || !read_pod_stream(in, ref_age_old)) {
      return false;
    }
    uint16_t alen = 0u;
    if (!read_pod_stream(in, alen)) return false;
    attribution_.resize(alen);
    if (alen > 0u && !in.read(attribution_.data(), static_cast<std::streamsize>(alen))) return false;
    if (!read_pod_stream(in, nv_u32) || !read_pod_stream(in, nt_u32) ||
        !read_pod_stream(in, scale_male) || !read_pod_stream(in, scale_age)) {
      return false;
    }
    if (nv_u32 < 100u || nv_u32 > 250000u || nt_u32 < 100u || nt_u32 > 500000u) return false;
    if (!read_landmarks_stream(in, lm_female) || !read_landmarks_stream(in, lm_male) ||
        !read_landmarks_stream(in, lm_aged)) {
      return false;
    }
    const size_t nv_f = static_cast<size_t>(nv_u32);
    const size_t nt_f = static_cast<size_t>(nt_u32);
    const size_t total_bytes = nv_f * (3u * sizeof(float) + 6u * sizeof(int16_t) + 2u * sizeof(float) + 16u) +
                               nt_f * 3u * sizeof(uint32_t);
    raw_payload.reset(new uint8_t[total_bytes]);
    if (!in.read(reinterpret_cast<char*>(raw_payload.get()), static_cast<std::streamsize>(total_bytes))) return false;
    payload_file_off = 0u;
    file_size = total_bytes;
  }

  const size_t nv = static_cast<size_t>(nv_u32);
  const size_t nt = static_cast<size_t>(nt_u32);
  std::array<size_t, 11u> offs{};
  size_t cur = payload_file_off;
  offs[0] = cur; cur += nv * 3u * sizeof(float);
  offs[1] = cur; cur += nv * 3u * sizeof(int16_t);
  offs[2] = cur; cur += nv * 3u * sizeof(int16_t);
  offs[3] = cur; cur += nv * 2u * sizeof(float);
  offs[4] = cur; cur += nv;
  offs[5] = cur; cur += nv;
  offs[6] = cur; cur += nv;
  offs[7] = cur; cur += nv;
  offs[8] = cur; cur += nv * 8u;
  offs[9] = cur; cur += nv * 4u;
  offs[10] = cur; cur += nt * 3u * sizeof(uint32_t);
  if (cur > file_size) return false;

  // Parallel direct read / unpack across 7 balanced disjoint tasks ordered largest-first.
  const size_t total_payload_bytes = cur - payload_file_off;
  constexpr size_t kParallelPayloadThreshold = 512u * 1024u;
  constexpr size_t kNumTasks = 7u;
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
    switch (ti) {
      case 0u: load_vec(indices, nt * 3u, offs[10]); break;
      case 1u: load_vec(pos_female, nv * 3u, offs[0]); break;
      case 2u: load_vec(facs_weights, nv * 8u, offs[8]); break;
      case 3u: load_vec(uv, nv * 2u, offs[3]); break;
      case 4u: load_vec(d_male, nv * 3u, offs[1]); break;
      case 5u: load_vec(d_age, nv * 3u, offs[2]); break;
      case 6u:
        load_vec(follicles, nv * 4u, offs[9]);
        load_vec(joint_id_a, nv, offs[4]);
        load_vec(joint_id_b, nv, offs[5]);
        load_vec(joint_w_a, nv, offs[6]);
        load_vec(vertex_mat, nv, offs[7]);
        break;
      default: break;
    }
  };

  if (total_payload_bytes >= kParallelPayloadThreshold && bs::default_num_threads() > 1u) {
    bs::parallel_for(0u, kNumTasks, run_task, 1u);
  } else {
    for (size_t ti = 0u; ti < kNumTasks; ++ti) run_task(ti);
  }

  if (!ok.load(std::memory_order_acquire)) return false;
  num_verts_ = nv_u32;
  num_tris_ = nt_u32;
  return true;
}

void FaceAtlas::register_search_dir_from_file(const std::string& sibling_file_path) {
  namespace fs = std::filesystem;
  const fs::path p = fs::path(sibling_file_path).parent_path();
  std::lock_guard<std::mutex> lk(g_face_dir_mtx);
  if (!p.empty()) {
    g_face_search_dirs.push_back(p.string());
    const fs::path parent = p.parent_path();
    if (!parent.empty()) {
      g_face_search_dirs.push_back((parent / "bodyparts3d").string());
    }
  }
}

const FaceAtlas* FaceAtlas::global() {
  static std::mutex init_mtx;
  static bool attempted = false;
  static FaceAtlas inst{};
  std::lock_guard<std::mutex> lk(init_mtx);
  if (inst.is_loaded()) return &inst;

  std::vector<std::string> candidates;
  {
    std::lock_guard<std::mutex> dlk(g_face_dir_mtx);
    for (const auto& d : g_face_search_dirs) {
      candidates.push_back(d + "/bs_face_atlas.bin");
    }
  }
  candidates.push_back("vault_staging/bodyparts3d/bs_face_atlas.bin");
  candidates.push_back("../vault_staging/bodyparts3d/bs_face_atlas.bin");
  candidates.push_back("../../vault_staging/bodyparts3d/bs_face_atlas.bin");

  for (const auto& c : candidates) {
    if (inst.load(c)) return &inst;
  }
  attempted = true;
  (void)attempted;
  return nullptr;
}

}  // namespace bs::anatomy
