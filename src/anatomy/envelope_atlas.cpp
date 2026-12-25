// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/envelope_atlas.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>

namespace bs::anatomy {

namespace {

std::mutex g_env_mutex;
std::string g_env_hint_dir;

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

bool EnvelopeAtlas::load(const std::string& path) {
  num_verts_ = 0u;
  num_tris_ = 0u;
  attribution_.clear();

  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) return false;

  char magic[8]{};
  if (!read_bytes(in, magic, 8u) || std::memcmp(magic, "BENV0001", 8u) != 0) return false;

  uint32_t version = 0u;
  if (!read_pod(in, version) || version != 1u) return false;
  if (!read_pod(in, ref_female_height_m)) return false;
  if (!read_pod(in, ref_male_height_m)) return false;
  if (!read_pod(in, ref_age_young)) return false;
  if (!read_pod(in, ref_age_old)) return false;
  if (!read_string(in, attribution_)) return false;

  uint32_t nv = 0u;
  uint32_t nt = 0u;
  if (!read_pod(in, nv) || !read_pod(in, nt)) return false;
  if (nv < 100u || nv > 200000u || nt < 100u || nt > 400000u) return false;
  if (!read_pod(in, scale_male) || !read_pod(in, scale_age)) return false;

  const size_t nvs = static_cast<size_t>(nv);
  const size_t nts = static_cast<size_t>(nt);
  pos_female.resize(nvs * 3u);
  d_male.resize(nvs * 3u);
  d_age.resize(nvs * 3u);
  joint_id_a.resize(nvs);
  joint_id_b.resize(nvs);
  joint_w_a.resize(nvs);
  part_region.resize(nvs);
  sat_region_id.resize(nvs);
  landmark_thin.resize(nvs);
  crease_tether.resize(nvs);
  fiber_oct.resize(nvs * 2u);
  indices.resize(nts * 3u);

  if (!read_bytes(in, pos_female.data(), pos_female.size() * sizeof(float))) return false;
  if (!read_bytes(in, d_male.data(), d_male.size() * sizeof(int16_t))) return false;
  if (!read_bytes(in, d_age.data(), d_age.size() * sizeof(int16_t))) return false;
  if (!read_bytes(in, joint_id_a.data(), joint_id_a.size())) return false;
  if (!read_bytes(in, joint_id_b.data(), joint_id_b.size())) return false;
  if (!read_bytes(in, joint_w_a.data(), joint_w_a.size())) return false;
  if (!read_bytes(in, part_region.data(), part_region.size())) return false;
  if (!read_bytes(in, sat_region_id.data(), sat_region_id.size())) return false;
  if (!read_bytes(in, landmark_thin.data(), landmark_thin.size())) return false;
  if (!read_bytes(in, crease_tether.data(), crease_tether.size())) return false;
  if (!read_bytes(in, fiber_oct.data(), fiber_oct.size())) return false;
  if (!read_bytes(in, indices.data(), indices.size() * sizeof(uint32_t))) return false;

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
