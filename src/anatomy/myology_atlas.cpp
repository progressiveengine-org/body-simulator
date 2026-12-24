// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/myology_atlas.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>

namespace bs::anatomy {

namespace {

std::mutex g_myo_mutex;
std::string g_hint_dir;

bool read_bytes(std::ifstream& in, void* dst, size_t n) {
  if (n == 0u) return true;
  in.read(static_cast<char*>(dst), static_cast<std::streamsize>(n));
  return static_cast<bool>(in);
}

template <typename T>
bool read_pod(std::ifstream& in, T& out) {
  return read_bytes(in, &out, sizeof(T));
}

bool read_string(std::ifstream& in, std::string& out) {
  uint16_t len = 0u;
  if (!read_pod(in, len)) return false;
  out.resize(len);
  if (len == 0u) return true;
  return read_bytes(in, out.data(), len);
}

}  // namespace

bool MyologyAtlas::load(const std::string& path) {
  structures_.clear();
  attribution_.clear();

  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) return false;

  char magic[8]{};
  if (!read_bytes(in, magic, 8u) || std::memcmp(magic, "BMYO0001", 8u) != 0) return false;

  uint32_t version = 0u;
  uint32_t count = 0u;
  if (!read_pod(in, version) || (version != 1u && version != 2u && version != 3u)) return false;
  if (!read_pod(in, count) || count == 0u || count > 2048u) return false;

  if (!read_pod(in, ref_female_height_m)) return false;
  if (!read_pod(in, ref_male_height_m)) return false;
  if (!read_pod(in, ref_age_young)) return false;
  if (!read_pod(in, ref_age_old)) return false;
  if (!read_string(in, attribution_)) return false;

  structures_.reserve(count);
  for (uint32_t i = 0u; i < count; ++i) {
    MyologyAtlasStructure s{};
    if (!read_string(in, s.fj_id)) return false;
    if (!read_string(in, s.fma_id)) return false;
    if (!read_string(in, s.name)) return false;
    if (!read_pod(in, s.region_id)) return false;
    if (!read_pod(in, s.side)) return false;
    if (!read_pod(in, s.is_aponeurosis)) return false;
    if (!read_pod(in, s.pad_)) return false;

    if (!read_pod(in, s.scale_male)) return false;
    if (!read_pod(in, s.scale_age)) return false;
    if (!read_pod(in, s.scale_bulge)) return false;
    if (!read_pod(in, s.volume_cm3_f)) return false;
    if (!read_pod(in, s.pcsa_cm2_f)) return false;
    if (!read_pod(in, s.rest_length_mm)) return false;

    if (!read_pod(in, s.num_verts) || !read_pod(in, s.num_tris)) return false;
    if (s.num_verts < 3u || s.num_verts > 200000u || s.num_tris < 1u || s.num_tris > 400000u) return false;

    const size_t nv = static_cast<size_t>(s.num_verts);
    const size_t nt = static_cast<size_t>(s.num_tris);
    s.pos_female.resize(nv * 3u);
    s.d_male.resize(nv * 3u);
    s.d_age.resize(nv * 3u);
    s.d_bulge.resize(nv * 3u);
    s.mat_id.resize(nv);
    s.ao.resize(nv);
    s.joint_id.resize(nv);
    s.joint_id_b.resize(nv);
    s.joint_w_a.resize(nv, 255u);
    s.indices.resize(nt * 3u);

    if (!read_bytes(in, s.pos_female.data(), s.pos_female.size() * sizeof(float))) return false;
    if (!read_bytes(in, s.d_male.data(), s.d_male.size() * sizeof(int16_t))) return false;
    if (!read_bytes(in, s.d_age.data(), s.d_age.size() * sizeof(int16_t))) return false;
    if (!read_bytes(in, s.d_bulge.data(), s.d_bulge.size() * sizeof(int16_t))) return false;
    if (!read_bytes(in, s.mat_id.data(), s.mat_id.size())) return false;
    if (!read_bytes(in, s.ao.data(), s.ao.size())) return false;
    if (!read_bytes(in, s.joint_id.data(), s.joint_id.size())) return false;
    if (version >= 2u) {
      if (!read_bytes(in, s.joint_id_b.data(), s.joint_id_b.size())) return false;
      if (!read_bytes(in, s.joint_w_a.data(), s.joint_w_a.size())) return false;
    } else {
      s.joint_id_b = s.joint_id;
    }
    if (version >= 3u) {
      s.fiber_oct.resize(nv * 2u);
      if (!read_bytes(in, s.fiber_oct.data(), s.fiber_oct.size())) return false;
    }
    if (!read_bytes(in, s.indices.data(), s.indices.size() * sizeof(uint32_t))) return false;

    structures_.push_back(std::move(s));
  }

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
