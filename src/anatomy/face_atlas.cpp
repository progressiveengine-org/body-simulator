// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/face_atlas.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>

namespace bs::anatomy {
namespace {

std::mutex g_face_dir_mtx;
std::vector<std::string> g_face_search_dirs;

template <typename T>
bool read_pod(std::ifstream& in, T& dst) {
  return static_cast<bool>(in.read(reinterpret_cast<char*>(&dst), sizeof(T)));
}

template <typename T>
bool read_vec(std::ifstream& in, std::vector<T>& dst, size_t count) {
  dst.resize(count);
  if (count == 0u) return true;
  return static_cast<bool>(in.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(count * sizeof(T))));
}

bool read_landmarks(std::ifstream& in, FaceAtlasLandmarks& lm) {
  return read_pod(in, lm.eye_l) && read_pod(in, lm.eye_r) && read_pod(in, lm.nose_tip) &&
         read_pod(in, lm.mouth_ctr) && read_pod(in, lm.chin_pt);
}

}  // namespace

bool FaceAtlas::load(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;

  char magic[8]{};
  if (!in.read(magic, 8) || std::memcmp(magic, "BFAC0001", 8) != 0) return false;

  uint32_t ver = 0u;
  if (!read_pod(in, ver) || ver != 1u) return false;
  if (!read_pod(in, ref_female_height_m) || !read_pod(in, ref_male_height_m) ||
      !read_pod(in, ref_age_young) || !read_pod(in, ref_age_old)) {
    return false;
  }

  uint16_t alen = 0u;
  if (!read_pod(in, alen)) return false;
  attribution_.resize(alen);
  if (alen > 0u && !in.read(attribution_.data(), static_cast<std::streamsize>(alen))) return false;

  if (!read_pod(in, num_verts_) || !read_pod(in, num_tris_) ||
      !read_pod(in, scale_male) || !read_pod(in, scale_age)) {
    return false;
  }
  if (num_verts_ < 100u || num_verts_ > 250000u || num_tris_ < 100u || num_tris_ > 500000u) return false;

  if (!read_landmarks(in, lm_female) || !read_landmarks(in, lm_male) || !read_landmarks(in, lm_aged)) {
    return false;
  }

  const size_t nv = static_cast<size_t>(num_verts_);
  const size_t nt = static_cast<size_t>(num_tris_);
  if (!read_vec(in, pos_female, nv * 3u) ||
      !read_vec(in, d_male, nv * 3u) ||
      !read_vec(in, d_age, nv * 3u) ||
      !read_vec(in, uv, nv * 2u) ||
      !read_vec(in, joint_id_a, nv) ||
      !read_vec(in, joint_id_b, nv) ||
      !read_vec(in, joint_w_a, nv) ||
      !read_vec(in, vertex_mat, nv) ||
      !read_vec(in, facs_weights, nv * 8u) ||
      !read_vec(in, follicles, nv * 4u) ||
      !read_vec(in, indices, nt * 3u)) {
    num_verts_ = 0u;
    num_tris_ = 0u;
    return false;
  }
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
