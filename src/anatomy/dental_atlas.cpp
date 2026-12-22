// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/dental_atlas.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>

namespace bs::anatomy {

namespace {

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

  std::vector<DentalAtlasTooth> loaded;
  loaded.reserve(num_teeth);
  for (uint32_t t = 0u; t < num_teeth; ++t) {
    DentalAtlasTooth td{};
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
    uint32_t c_nv = 0u, c_nt = 0u, r_nv = 0u, r_nt = 0u;
    if (!read_val(ptr, end, c_nv) || !read_val(ptr, end, c_nt) ||
        !read_val(ptr, end, r_nv) || !read_val(ptr, end, r_nt)) {
      return false;
    }
    const size_t c_pos_bytes = static_cast<size_t>(c_nv) * 3u * sizeof(float);
    const size_t c_ao_bytes  = static_cast<size_t>(c_nv);
    const size_t c_u_bytes   = static_cast<size_t>(c_nv);
    const size_t c_idx_bytes = static_cast<size_t>(c_nt) * 3u * sizeof(uint32_t);
    const size_t r_pos_bytes = static_cast<size_t>(r_nv) * 3u * sizeof(float);
    const size_t r_ao_bytes  = static_cast<size_t>(r_nv);
    const size_t r_idx_bytes = static_cast<size_t>(r_nt) * 3u * sizeof(uint32_t);
    const size_t need = c_pos_bytes + c_ao_bytes + c_u_bytes + c_idx_bytes + r_pos_bytes + r_ao_bytes + r_idx_bytes;
    if (static_cast<size_t>(end - ptr) < need) return false;

    td.crown_pos.resize(static_cast<size_t>(c_nv) * 3u);
    std::memcpy(td.crown_pos.data(), ptr, c_pos_bytes); ptr += c_pos_bytes;
    td.crown_ao.resize(c_nv);
    std::memcpy(td.crown_ao.data(), ptr, c_ao_bytes); ptr += c_ao_bytes;
    td.crown_u.resize(c_nv);
    std::memcpy(td.crown_u.data(), ptr, c_u_bytes); ptr += c_u_bytes;
    td.crown_idx.resize(static_cast<size_t>(c_nt) * 3u);
    std::memcpy(td.crown_idx.data(), ptr, c_idx_bytes); ptr += c_idx_bytes;

    td.root_pos.resize(static_cast<size_t>(r_nv) * 3u);
    std::memcpy(td.root_pos.data(), ptr, r_pos_bytes); ptr += r_pos_bytes;
    td.root_ao.resize(r_nv);
    std::memcpy(td.root_ao.data(), ptr, r_ao_bytes); ptr += r_ao_bytes;
    td.root_idx.resize(static_cast<size_t>(r_nt) * 3u);
    std::memcpy(td.root_idx.data(), ptr, r_idx_bytes); ptr += r_idx_bytes;

    loaded.push_back(std::move(td));
  }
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
