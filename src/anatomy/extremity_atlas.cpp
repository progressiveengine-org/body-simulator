// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/extremity_atlas.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>

namespace bs::anatomy {
namespace {

std::mutex g_ext_dir_mtx;
std::vector<std::string> g_ext_search_dirs;

template <typename T>
bool read_pod(std::ifstream& in, T& out) {
  return static_cast<bool>(in.read(reinterpret_cast<char*>(&out), static_cast<std::streamsize>(sizeof(T))));
}

template <typename T>
bool read_vec(std::ifstream& in, std::vector<T>& out, size_t count) {
  out.resize(count);
  if (count == 0u) return true;
  return static_cast<bool>(
      in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(count * sizeof(T))));
}

}  // namespace

bool ExtremityAtlas::load(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) return false;

  char magic[8]{};
  if (!in.read(magic, 8) || std::memcmp(magic, "BEXT0001", 8) != 0) return false;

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
  if (num_verts_ < 100u || num_verts_ > 150000u || num_tris_ < 100u || num_tris_ > 300000u) return false;

  const size_t nv = static_cast<size_t>(num_verts_);
  const size_t nt = static_cast<size_t>(num_tris_);
  if (!read_vec(in, pos_female, nv * 3u) ||
      !read_vec(in, d_male, nv * 3u) ||
      !read_vec(in, d_age, nv * 3u) ||
      !read_vec(in, part_id, nv) ||
      !read_vec(in, digit_id, nv) ||
      !read_vec(in, phal_id, nv) ||
      !read_vec(in, joint_id_a, nv) ||
      !read_vec(in, joint_id_b, nv) ||
      !read_vec(in, joint_w_a, nv) ||
      !read_vec(in, vertex_mat, nv) ||
      !read_vec(in, indices, nt * 3u)) {
    num_verts_ = 0u;
    num_tris_ = 0u;
    return false;
  }
  return true;
}

void ExtremityAtlas::register_search_dir_from_file(const std::string& sibling_file_path) {
  namespace fs = std::filesystem;
  const fs::path p = fs::path(sibling_file_path).parent_path();
  std::lock_guard<std::mutex> lk(g_ext_dir_mtx);
  if (!p.empty()) {
    g_ext_search_dirs.push_back(p.string());
    const fs::path parent = p.parent_path();
    if (!parent.empty()) {
      g_ext_search_dirs.push_back((parent / "bodyparts3d").string());
    }
  }
}

const ExtremityAtlas* ExtremityAtlas::global() {
  static std::mutex load_mtx;
  static ExtremityAtlas inst{};
  static bool attempted = false;

  std::lock_guard<std::mutex> lk(load_mtx);
  if (inst.is_loaded()) return &inst;
  if (attempted) return nullptr;

  std::vector<std::string> candidates;
  {
    std::lock_guard<std::mutex> dlk(g_ext_dir_mtx);
    for (const auto& d : g_ext_search_dirs) {
      candidates.push_back((std::filesystem::path(d) / "bs_extremity_atlas.bin").string());
    }
  }
  candidates.push_back("vault_staging/bodyparts3d/bs_extremity_atlas.bin");
  candidates.push_back("../vault_staging/bodyparts3d/bs_extremity_atlas.bin");
  candidates.push_back("../../vault_staging/bodyparts3d/bs_extremity_atlas.bin");

  for (const auto& c : candidates) {
    if (std::filesystem::exists(c) && inst.load(c)) {
      attempted = true;
      return &inst;
    }
  }
  attempted = true;
  return nullptr;
}

}  // namespace bs::anatomy
