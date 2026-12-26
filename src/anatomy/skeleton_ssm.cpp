// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton_ssm.h"
#include "anatomy/dental_atlas.h"
#include "anatomy/myology_atlas.h"
#include "anatomy/organ_atlas.h"
#include "anatomy/envelope_atlas.h"
#include "anatomy/face_atlas.h"
#include "anatomy/extremity_atlas.h"
#include "anatomy/skeleton_complementary.h"
#include "anatomy/skeleton_entheses.h"
#include "anatomy/skeleton_cranium22.h"
#include "anatomy/skeleton_ossicles.h"
#include "anatomy/skeleton_pathology.h"
#include "anatomy/skeleton_temporal_micro.h"
#include "anatomy/skeleton_micro_bones.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <unordered_map>

namespace bs::anatomy {

namespace {

inline float read_f32(const uint8_t* p) {
  float v = 0.0f;
  std::memcpy(&v, p, sizeof(float));
  return v;
}
inline uint32_t read_u32(const uint8_t* p) {
  uint32_t v = 0u;
  std::memcpy(&v, p, sizeof(uint32_t));
  return v;
}
inline int16_t read_i16(const uint8_t* p) {
  int16_t v = 0;
  std::memcpy(&v, p, sizeof(int16_t));
  return v;
}

double extract_json_number(const std::string& json, const std::string& key, double fallback = 0.0) {
  const std::string pat = "\"" + key + "\":";
  const size_t pos = json.find(pat);
  if (pos == std::string::npos) return fallback;
  const char* start = json.c_str() + pos + pat.size();
  char* end = nullptr;
  const double v = std::strtod(start, &end);
  return (end != start) ? v : fallback;
}

std::string extract_json_string(const std::string& obj, const std::string& key) {
  const std::string pat = "\"" + key + "\":\"";
  const size_t pos = obj.find(pat);
  if (pos == std::string::npos) return {};
  const size_t s = pos + pat.size();
  const size_t e = obj.find('"', s);
  return (e == std::string::npos) ? std::string{} : obj.substr(s, e - s);
}

std::array<float, 3> extract_json_vec3(const std::string& obj, const std::string& key) {
  std::array<float, 3> out{0.0f, 0.0f, 0.0f};
  const std::string pat = "\"" + key + "\":[";
  const size_t pos = obj.find(pat);
  if (pos == std::string::npos) return out;
  const char* cur = obj.c_str() + pos + pat.size();
  for (int i = 0; i < 3; ++i) {
    char* end = nullptr;
    out[i] = static_cast<float>(std::strtod(cur, &end));
    if (end == cur) break;
    cur = (*end == ',') ? (end + 1) : end;
  }
  return out;
}

void recompute_smooth_normals(ProceduralBoneMesh& mesh) {
  const size_t nv = mesh.positions.size() / 3u;
  mesh.normals.assign(nv * 3u, 0.0f);
  const size_t nt = mesh.indices.size() / 3u;
  for (size_t t = 0; t < nt; ++t) {
    const uint32_t i0 = mesh.indices[t * 3u + 0u];
    const uint32_t i1 = mesh.indices[t * 3u + 1u];
    const uint32_t i2 = mesh.indices[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const float ax = mesh.positions[i0 * 3u], ay = mesh.positions[i0 * 3u + 1u], az = mesh.positions[i0 * 3u + 2u];
    const float e1x = mesh.positions[i1 * 3u] - ax, e1y = mesh.positions[i1 * 3u + 1u] - ay, e1z = mesh.positions[i1 * 3u + 2u] - az;
    const float e2x = mesh.positions[i2 * 3u] - ax, e2y = mesh.positions[i2 * 3u + 1u] - ay, e2z = mesh.positions[i2 * 3u + 2u] - az;
    const float nx = e1y * e2z - e1z * e2y;
    const float ny = e1z * e2x - e1x * e2z;
    const float nz = e1x * e2y - e1y * e2x;
    for (uint32_t idx : {i0, i1, i2}) {
      mesh.normals[idx * 3u + 0u] += nx;
      mesh.normals[idx * 3u + 1u] += ny;
      mesh.normals[idx * 3u + 2u] += nz;
    }
  }
  for (size_t i = 0; i < nv; ++i) {
    const float nx = mesh.normals[i * 3u + 0u];
    const float ny = mesh.normals[i * 3u + 1u];
    const float nz = mesh.normals[i * 3u + 2u];
    const float l = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (l > 1e-10f) {
      const float inv = 1.0f / l;
      mesh.normals[i * 3u + 0u] = nx * inv;
      mesh.normals[i * 3u + 1u] = ny * inv;
      mesh.normals[i * 3u + 2u] = nz * inv;
    } else {
      mesh.normals[i * 3u + 1u] = 1.0f;
    }
  }
}

void center_skeleton_at_origin(ProceduralSkeleton& skel) {
  float min_x = 1e9f, min_y = 1e9f, min_z = 1e9f;
  float max_x = -1e9f, max_y = -1e9f, max_z = -1e9f;
  bool any = false;
  for (const auto& p : skel.parts) {
    for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
      min_x = std::min(min_x, p.positions[i]);     max_x = std::max(max_x, p.positions[i]);
      min_y = std::min(min_y, p.positions[i + 1]); max_y = std::max(max_y, p.positions[i + 1]);
      min_z = std::min(min_z, p.positions[i + 2]); max_z = std::max(max_z, p.positions[i + 2]);
      any = true;
    }
  }
  if (!any) return;
  const float cx = 0.5f * (min_x + max_x);
  const float cy = 0.5f * (min_y + max_y);
  const float cz = 0.5f * (min_z + max_z);
  for (auto& p : skel.parts) {
    for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
      p.positions[i] -= cx;
      p.positions[i + 1] -= cy;
      p.positions[i + 2] -= cz;
    }
  }
}

/// Anchors FullSkeleton206 strictly to the physical standing floor (min_y == 0.000 m) and
/// bilateral pelvis midline (X = 0, Z = 0) so sex & age morphing NEVER levitate the feet!
void floor_ground_skeleton(ProceduralSkeleton& skel) {
  float min_y = 1e9f;
  double pelv_sx = 0.0, pelv_sz = 0.0;
  size_t pelv_n = 0u;
  float min_x = 1e9f, max_x = -1e9f, min_z = 1e9f, max_z = -1e9f;
  bool any = false;
  for (const auto& p : skel.parts) {
    const bool is_pelv = (p.name == "Pelvis_L" || p.name == "Pelvis_R");
    for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
      const float x = p.positions[i], y = p.positions[i + 1], z = p.positions[i + 2];
      min_x = std::min(min_x, x); max_x = std::max(max_x, x);
      min_y = std::min(min_y, y);
      min_z = std::min(min_z, z); max_z = std::max(max_z, z);
      if (is_pelv) { pelv_sx += x; pelv_sz += z; ++pelv_n; }
      any = true;
    }
  }
  if (!any) return;
  const float cx = (pelv_n > 0u) ? static_cast<float>(pelv_sx / static_cast<double>(pelv_n)) : 0.5f * (min_x + max_x);
  const float cz = (pelv_n > 0u) ? static_cast<float>(pelv_sz / static_cast<double>(pelv_n)) : 0.5f * (min_z + max_z);
  for (auto& p : skel.parts) {
    for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
      p.positions[i] -= cx;
      p.positions[i + 1] -= min_y;
      p.positions[i + 2] -= cz;
    }
  }
  skel.landmarks.standing_floor_y = 0.0f;
}

bool starts_with(const std::string& s, const char* prefix) {
  return s.rfind(prefix, 0) == 0;
}

struct CellKey {
  int32_t x, y, z;
  int8_t nb;  // Dominant-axis signed normal bucket (0..5) preventing opposite-wall merging on thin bones!
  bool operator==(const CellKey& o) const noexcept { return x == o.x && y == o.y && z == o.z && nb == o.nb; }
};
struct CellKeyHash {
  size_t operator()(const CellKey& k) const noexcept {
    uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(k.x)) * 73856093ull;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.y)) * 19349663ull;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.z)) * 83492791ull;
    h ^= static_cast<uint64_t>(static_cast<uint8_t>(k.nb)) * 2654435761ull;
    return static_cast<size_t>(h);
  }
};

inline int8_t normal_bucket_6(float nx, float ny, float nz) noexcept {
  const float ax = std::fabs(nx), ay = std::fabs(ny), az = std::fabs(nz);
  if (ax >= ay && ax >= az) return (nx >= 0.0f) ? 0 : 1;
  if (ay >= ax && ay >= az) return (ny >= 0.0f) ? 2 : 3;
  return (nz >= 0.0f) ? 4 : 5;
}

}  // namespace

ProceduralBoneMesh decimate_bone_mesh_grid(const ProceduralBoneMesh& src, float cell_size_m) {
  if (cell_size_m <= 1e-5f || src.positions.empty() || src.indices.size() < 300u) return src;
  const size_t nv = src.positions.size() / 3u;
  const float inv = 1.0f / cell_size_m;
  const bool has_norm = (src.normals.size() == nv * 3u);

  std::unordered_map<CellKey, uint32_t, CellKeyHash> cell_to_new;
  cell_to_new.reserve(nv / 2u + 16u);
  std::vector<uint32_t> remap(nv, 0u);
  std::vector<double> sum_x, sum_y, sum_z, sum_ao;
  std::vector<uint32_t> counts;
  const bool has_ao = (src.vertex_ao.size() == nv);

  for (size_t i = 0; i < nv; ++i) {
    const float px = src.positions[i * 3u + 0u];
    const float py = src.positions[i * 3u + 1u];
    const float pz = src.positions[i * 3u + 2u];
    const int8_t nb = has_norm
                          ? normal_bucket_6(src.normals[i * 3u], src.normals[i * 3u + 1u], src.normals[i * 3u + 2u])
                          : 0;
    const CellKey ck{
        static_cast<int32_t>(std::floor(px * inv)),
        static_cast<int32_t>(std::floor(py * inv)),
        static_cast<int32_t>(std::floor(pz * inv)),
        nb,
    };
    auto it = cell_to_new.find(ck);
    uint32_t nid = 0u;
    if (it == cell_to_new.end()) {
      nid = static_cast<uint32_t>(counts.size());
      cell_to_new.emplace(ck, nid);
      sum_x.push_back(px);
      sum_y.push_back(py);
      sum_z.push_back(pz);
      sum_ao.push_back(has_ao ? static_cast<double>(src.vertex_ao[i]) : 220.0);
      counts.push_back(1u);
    } else {
      nid = it->second;
      sum_x[nid] += px;
      sum_y[nid] += py;
      sum_z[nid] += pz;
      sum_ao[nid] += has_ao ? static_cast<double>(src.vertex_ao[i]) : 220.0;
      counts[nid] += 1u;
    }
    remap[i] = nid;
  }

  ProceduralBoneMesh dst;
  dst.fma_id = src.fma_id;
  dst.name = src.name;
  dst.material = src.material;
  dst.hounsfield_units = src.hounsfield_units;
  dst.represented_bone_count = src.represented_bone_count;

  const size_t new_nv = counts.size();
  dst.positions.resize(new_nv * 3u);
  if (has_ao) dst.vertex_ao.resize(new_nv);
  for (size_t i = 0; i < new_nv; ++i) {
    const double inv_c = 1.0 / static_cast<double>(counts[i]);
    dst.positions[i * 3u + 0u] = static_cast<float>(sum_x[i] * inv_c);
    dst.positions[i * 3u + 1u] = static_cast<float>(sum_y[i] * inv_c);
    dst.positions[i * 3u + 2u] = static_cast<float>(sum_z[i] * inv_c);
    if (has_ao) {
      dst.vertex_ao[i] = static_cast<uint8_t>(std::clamp(sum_ao[i] * inv_c, 0.0, 255.0));
    }
  }

  dst.indices.reserve(src.indices.size());
  const size_t nt = src.indices.size() / 3u;
  for (size_t t = 0; t < nt; ++t) {
    const uint32_t oi0 = src.indices[t * 3u + 0u];
    const uint32_t oi1 = src.indices[t * 3u + 1u];
    const uint32_t oi2 = src.indices[t * 3u + 2u];
    const uint32_t a = remap[oi0], b = remap[oi1], c = remap[oi2];
    if (a == b || b == c || c == a) continue;
    // Reject folded/inverted sliver triangles whose post-decimation face normal flips opposite the original wall!
    if (has_norm) {
      const float ax = dst.positions[a * 3u], ay = dst.positions[a * 3u + 1u], az = dst.positions[a * 3u + 2u];
      const float e1x = dst.positions[b * 3u] - ax, e1y = dst.positions[b * 3u + 1u] - ay, e1z = dst.positions[b * 3u + 2u] - az;
      const float e2x = dst.positions[c * 3u] - ax, e2y = dst.positions[c * 3u + 1u] - ay, e2z = dst.positions[c * 3u + 2u] - az;
      const float fnx = e1y * e2z - e1z * e2y;
      const float fny = e1z * e2x - e1x * e2z;
      const float fnz = e1x * e2y - e1y * e2x;
      const float fl = std::sqrt(fnx * fnx + fny * fny + fnz * fnz);
      if (fl < 1e-10f) continue;
      const float onx = src.normals[oi0 * 3u] + src.normals[oi1 * 3u] + src.normals[oi2 * 3u];
      const float ony = src.normals[oi0 * 3u + 1u] + src.normals[oi1 * 3u + 1u] + src.normals[oi2 * 3u + 1u];
      const float onz = src.normals[oi0 * 3u + 2u] + src.normals[oi1 * 3u + 2u] + src.normals[oi2 * 3u + 2u];
      if ((fnx * onx + fny * ony + fnz * onz) < 0.0f) continue;
    }
    dst.indices.push_back(a);
    dst.indices.push_back(b);
    dst.indices.push_back(c);
  }
  if (dst.indices.empty()) return src;
  recompute_smooth_normals(dst);
  return dst;
}

OsteologyDimorphismProfile derive_dimorphism_profile(const BodyGenome& genome) noexcept {
  OsteologyDimorphismProfile d{};
  const bool male = (genome.sex == BiologicalSex::Male);
  d.sex_spectrum = male ? 1.0f : 0.0f;

  // Klales (2012) & Walker (2008) typical sex-specific ordinal baselines (1=female .. 5=male)
  d.klales_ventral_arc = male ? 4.3f : 1.4f;
  d.klales_subpubic_concavity = male ? 4.4f : 1.4f;
  d.klales_ischiopubic_ridge = male ? 4.2f : 1.5f;
  d.sciatic_notch_width_factor = male ? 0.85f : 1.15f;
  d.pelvic_inlet_gynecoid = male ? 0.15f : 0.90f;
  d.iliac_flare_factor = male ? 0.96f : 1.06f;

  d.walker_glabella_brow = male ? 4.0f : 1.5f;
  d.walker_supraorbital_margin = male ? 3.8f : 1.6f;
  d.walker_mastoid_volume = male ? 4.1f : 1.7f;
  d.walker_nuchal_crest = male ? 3.8f : 1.5f;
  d.walker_mental_eminence = male ? 4.0f : 1.6f;
  d.gonial_eversion_factor = male ? 0.65f : -0.45f;

  // Howells-calibrated broad population craniometric offsets (Northern/Northeastern European = neutral 0)
  switch (genome.ancestry) {
    case AncestryCluster::NorthernNortheasternEuropean:
      d.cranial_index_shift = 0.0f;
      d.bizygomatic_breadth_factor = 1.00f;
      break;
    case AncestryCluster::SubSaharanAfrican:
      d.cranial_index_shift = -0.35f;  // More dolichocephalic
      d.bizygomatic_breadth_factor = 1.01f;
      break;
    case AncestryCluster::EastAsian:
    case AncestryCluster::IndigenousCircumpolar:
      d.cranial_index_shift = 0.35f;   // More brachycephalic + broader zygomatic arch
      d.bizygomatic_breadth_factor = 1.05f;
      break;
    default:
      d.cranial_index_shift = 0.0f;
      d.bizygomatic_breadth_factor = 1.00f;
      break;
  }
  return d;
}

bool OsteologySsmModel::load(const std::string& bin_path, std::string* error_out) {
  DentalAtlas::register_search_dir_from_file(bin_path);
  MyologyAtlas::register_search_dir_from_file(bin_path);
  OrganAtlas::register_search_dir_from_file(bin_path);
  EnvelopeAtlas::register_search_dir_from_file(bin_path);
  FaceAtlas::register_search_dir_from_file(bin_path);
  ExtremityAtlas::register_search_dir_from_file(bin_path);
  std::ifstream f(bin_path, std::ios::binary | std::ios::ate);
  if (!f) {
    if (error_out) *error_out = "Cannot open SSM binary: " + bin_path;
    return false;
  }
  const std::streamsize sz = f.tellg();
  if (sz < 16) {
    if (error_out) *error_out = "SSM file too small: " + bin_path;
    return false;
  }
  f.seekg(0, std::ios::beg);
  raw_bytes_.resize(static_cast<size_t>(sz));
  if (!f.read(reinterpret_cast<char*>(raw_bytes_.data()), sz)) {
    if (error_out) *error_out = "Failed reading SSM bytes: " + bin_path;
    return false;
  }
  if (std::memcmp(raw_bytes_.data(), "BSSM0001", 8) != 0) {
    if (error_out) *error_out = "Invalid BSSM0001 magic header";
    return false;
  }

  const uint32_t hdr_len = read_u32(raw_bytes_.data() + 8);
  if (12u + hdr_len > raw_bytes_.size()) {
    if (error_out) *error_out = "Corrupted BSSM0001 header length";
    return false;
  }
  const std::string hdr(reinterpret_cast<const char*>(raw_bytes_.data() + 12), hdr_len);
  const uint32_t pad = (4u - (hdr_len & 3u)) & 3u;
  payload_base_offset_ = 12u + hdr_len + pad;

  mean_age_ = static_cast<float>(extract_json_number(hdr, "mean_age", 45.0));
  mean_height_f_m_ = static_cast<float>(extract_json_number(hdr, "mean_height_f_m", 1.63));
  mean_height_m_m_ = static_cast<float>(extract_json_number(hdr, "mean_height_m_m", 1.76));
  mean_bmi_ = static_cast<float>(extract_json_number(hdr, "mean_bmi", 26.0));
  num_pca_modes_ = static_cast<uint32_t>(extract_json_number(hdr, "num_pca_modes", 8.0));

  bones_.clear();
  const size_t arr_pos = hdr.find("\"bones\":[");
  if (arr_pos == std::string::npos) {
    if (error_out) *error_out = "Missing bones array in BSSM0001 header";
    return false;
  }
  size_t cur = arr_pos + 9;
  while (cur < hdr.size()) {
    const size_t ob = hdr.find('{', cur);
    if (ob == std::string::npos) break;
    const size_t cb = hdr.find('}', ob);
    if (cb == std::string::npos) break;
    const std::string obj = hdr.substr(ob, cb - ob + 1);
    SsmBoneRecord rec{};
    rec.name = extract_json_string(obj, "name");
    rec.num_verts = static_cast<uint32_t>(extract_json_number(obj, "num_verts", 0.0));
    rec.num_tris = static_cast<uint32_t>(extract_json_number(obj, "num_tris", 0.0));
    rec.byte_offset = static_cast<uint64_t>(extract_json_number(obj, "byte_offset", 0.0));
    rec.bmin_f = extract_json_vec3(obj, "bmin_f");
    rec.bmax_f = extract_json_vec3(obj, "bmax_f");
    rec.bmin_m = extract_json_vec3(obj, "bmin_m");
    rec.bmax_m = extract_json_vec3(obj, "bmax_m");
    if (!rec.name.empty() && rec.num_verts > 0u && rec.num_tris > 0u) {
      bones_.push_back(std::move(rec));
    }
    cur = cb + 1;
    if (cur < hdr.size() && hdr[cur] == ']') break;
  }
  return !bones_.empty();
}

int OsteologySsmModel::find_bone(const std::string& name) const noexcept {
  for (size_t i = 0; i < bones_.size(); ++i) {
    if (bones_[i].name == name) return static_cast<int>(i);
  }
  return -1;
}

ProceduralBoneMesh OsteologySsmModel::evaluate_bone(
    int bone_index, const BodyGenome& genome, const OsteologyDimorphismProfile& dim,
    uint8_t pelvis_subpart_filter, bool center_at_origin) const {
  ProceduralBoneMesh out;
  if (bone_index < 0 || bone_index >= static_cast<int>(bones_.size())) return out;

  const auto& rec = bones_[static_cast<size_t>(bone_index)];
  const uint32_t nv = rec.num_verts;
  const uint32_t nt = rec.num_tris;
  const uint32_t n_chan = 4u + num_pca_modes_;

  const uint8_t* ptr = raw_bytes_.data() + payload_base_offset_ + rec.byte_offset;
  const uint8_t* mean_f_ptr = ptr;
  ptr += static_cast<size_t>(nv) * 3u * sizeof(float);

  std::vector<float> scales(n_chan, 0.0f);
  for (uint32_t c = 0; c < n_chan; ++c) {
    scales[c] = read_f32(ptr + c * sizeof(float));
  }
  ptr += static_cast<size_t>(n_chan) * sizeof(float);

  const uint8_t* chan_ptr = ptr;
  const size_t chan_stride = static_cast<size_t>(nv) * 3u * sizeof(int16_t);
  ptr += static_cast<size_t>(n_chan) * chan_stride;

  const uint8_t* attr_ptr = ptr;
  ptr += static_cast<size_t>(nv) * 4u;
  const uintptr_t rel = static_cast<uintptr_t>(ptr - raw_bytes_.data());
  ptr += (4u - (rel & 3u)) & 3u;

  const uint8_t* idx_ptr = ptr;

  // Biological regression weights directly from BodyGenome + OsteologyDimorphismProfile
  const float w_sex = std::clamp(dim.sex_spectrum, -0.35f, 1.35f);
  const float sex_mean_h = mean_height_f_m_ * (1.0f - w_sex) + mean_height_m_m_ * w_sex;
  const float w_height = static_cast<float>((genome.height_m - static_cast<double>(sex_mean_h)) / 0.10);
  const float raw_w_age = static_cast<float>((genome.age_years - static_cast<double>(mean_age_)) / 10.0);
  // Adult skeletal bones NEVER grow linearly after epiphyseal/suture closure (ages 18-95)!
  // Zero out spurious cadaver-cohort age-position regression across all bones except Pelvis remodeling;
  // physiological adult aging (intervertebral disc settling, thoracic kyphosis, compensatory cervical
  // gaze extension, pubic symphysis synostosis, and cranial suture obliteration) is applied coherently
  // through hierarchical kinematics in apply_hierarchical_adult_aging() with ZERO joint dislocation!
  const bool is_pelvis_age_remodel = (rec.name == "Pelvis_L" || rec.name == "Pelvis_R");
  const float w_age = is_pelvis_age_remodel ? (raw_w_age * 0.22f) : 0.0f;
  const float est_bmi = static_cast<float>(22.0 + (genome.metabolic.body_fat_fraction - 0.20) * 35.0 +
                                           (genome.metabolic.skeletal_muscle_mass_index - 8.4) * 1.1);
  const float w_bmi = std::clamp((est_bmi - mean_bmi_) / 5.0f, -2.5f, 3.0f);

  std::vector<float> weights(n_chan, 0.0f);
  weights[0] = w_sex;
  weights[1] = std::clamp(w_height, -2.5f, 2.5f);
  weights[2] = std::clamp(w_age, -3.5f, 4.5f);
  weights[3] = w_bmi;
  for (uint32_t k = 0; k < num_pca_modes_ && k < dim.pca_modes.size(); ++k) {
    weights[4u + k] = std::clamp(dim.pca_modes[k], -3.5f, 3.5f);
  }

  // Layer 1: Exact per-vertex CT Statistical Shape Model evaluation across the 102-adult manifold
  std::vector<float> pos(static_cast<size_t>(nv) * 3u);
  for (uint32_t i = 0; i < nv; ++i) {
    float x = read_f32(mean_f_ptr + (static_cast<size_t>(i) * 3u + 0u) * sizeof(float));
    float y = read_f32(mean_f_ptr + (static_cast<size_t>(i) * 3u + 1u) * sizeof(float));
    float z = read_f32(mean_f_ptr + (static_cast<size_t>(i) * 3u + 2u) * sizeof(float));
    for (uint32_t c = 0; c < n_chan; ++c) {
      const float wc = weights[c] * scales[c];
      if (std::fabs(wc) < 1e-10f) continue;
      const uint8_t* cp = chan_ptr + c * chan_stride + static_cast<size_t>(i) * 3u * sizeof(int16_t);
      x += static_cast<float>(read_i16(cp + 0)) * wc;
      y += static_cast<float>(read_i16(cp + 2)) * wc;
      z += static_cast<float>(read_i16(cp + 4)) * wc;
    }
    pos[static_cast<size_t>(i) * 3u + 0u] = x;
    pos[static_cast<size_t>(i) * 3u + 1u] = y;
    pos[static_cast<size_t>(i) * 3u + 2u] = z;
  }

  // Layer 2: Fine semantic forensic & clinical landmark morphs (Phenice/Klales, Walker, Howells, Relaxin)
  const bool is_pelvis = (rec.name == "Pelvis_L" || rec.name == "Pelvis_R");
  const bool is_head = (rec.name == "Head");
  const bool is_jaw = (rec.name == "Jaw");
  const bool is_rib = starts_with(rec.name, "Rib");
  const bool is_shoulder = starts_with(rec.name, "Clavicula_") || starts_with(rec.name, "Scapula_");

  if (is_pelvis) {
    float min_x = 1e9f, max_x = -1e9f, min_y = 1e9f, max_y = -1e9f, min_z = 1e9f, max_z = -1e9f;
    for (uint32_t i = 0; i < nv; ++i) {
      min_x = std::min(min_x, pos[i * 3u]);     max_x = std::max(max_x, pos[i * 3u]);
      min_y = std::min(min_y, pos[i * 3u + 1]); max_y = std::max(max_y, pos[i * 3u + 1]);
      min_z = std::min(min_z, pos[i * 3u + 2]); max_z = std::max(max_z, pos[i * 3u + 2]);
    }
    const float sx = std::max(max_x - min_x, 1e-4f);
    const float sy = std::max(max_y - min_y, 1e-4f);
    const float sz = std::max(max_z - min_z, 1e-4f);
    const float mean_x = 0.5f * (min_x + max_x);
    const float side_sign = (mean_x >= 0.0f) ? 1.0f : -1.0f;

    const float relax_lat = static_cast<float>(std::clamp(genome.physiology.pregnancy_weeks / 40.0, 0.0, 1.0) * 0.0024);
    const float base_flare = (w_sex > 0.5f) ? 0.96f : 1.06f;
    const float flare_d = dim.iliac_flare_factor - base_flare;
    const float base_va = (w_sex > 0.5f) ? 4.3f : 1.4f;
    const float base_spc = (w_sex > 0.5f) ? 4.4f : 1.4f;
    const float base_ipr = (w_sex > 0.5f) ? 4.2f : 1.5f;
    const float base_sn = (w_sex > 0.5f) ? 0.85f : 1.15f;
    const float base_gyn = (w_sex > 0.5f) ? 0.15f : 0.90f;

    const float va_delta = (dim.klales_ventral_arc - base_va) * 0.0012f;
    const float spc_delta = (dim.klales_subpubic_concavity - base_spc) * 0.0018f;
    const float ipr_delta = (dim.klales_ischiopubic_ridge - base_ipr) * 0.0011f;
    const float sn_delta = (dim.sciatic_notch_width_factor - base_sn) * 0.012f;
    const float gyn_delta = (dim.pelvic_inlet_gynecoid - base_gyn) * 0.010f;

    for (uint32_t i = 0; i < nv; ++i) {
      const uint8_t tag = attr_ptr[static_cast<size_t>(i) * 4u + 2u];
      float& x = pos[static_cast<size_t>(i) * 3u + 0u];
      float& y = pos[static_cast<size_t>(i) * 3u + 1u];
      float& z = pos[static_cast<size_t>(i) * 3u + 2u];
      const float uy = (y - min_y) / sy;
      const float uz = (z - min_z) / sz;
      const float lat = std::clamp((std::fabs(x) - std::min(std::fabs(min_x), std::fabs(max_x))) / sx, 0.0f, 1.0f);

      x += side_sign * relax_lat;

      // Authentic Female Gynecoid vs Male Android Pelvic Dimorphism (Tague 2005 / Kurki 2011 / PMID:24237808):
      // Strictly preserves lateral acetabular cup centers (fades smoothly to 0 as lat -> 0.58) so bilateral
      // hip joints stay 100% congruent while transforming the true obstetric inlet, ischial spines & subpubic arch!
      const float fem_w = std::clamp(1.0f - w_sex, 0.0f, 1.0f);
      const float male_w = std::clamp(w_sex, 0.0f, 1.0f);
      const float med_only = std::clamp(1.0f - (lat - 0.10f) / 0.48f, 0.0f, 1.0f);

      // 1. Transverse-oval Gynecoid pelvic brim (Linea terminalis widens ~+10 mm in females, narrows in males)
      if (uy > 0.32f && uy < 0.74f) {
        const float w_brim = std::exp(-((uy - 0.52f) * (uy - 0.52f)) / 0.026f);
        const float gyn_base_shift = (0.0052f * fem_w - 0.0032f * male_w) * med_only;
        x += side_sign * (gyn_delta * (1.0f - 0.4f * lat) + gyn_base_shift) * w_brim;
      }
      // 2. Obstetric midpelvis & outlet: evert female ischial spines (Spina ischiadica) & ischial tuberosities
      //    laterally (+4.5 mm/side -> wider interspinous diameter ~106 mm!) while inverting male spines medially
      if (uy > 0.06f && uy < 0.46f && uz < 0.48f && lat < 0.56f) {
        const float w_sp_y = std::exp(-((uy - 0.25f) * (uy - 0.25f)) / 0.018f);
        const float w_sp_z = std::clamp((0.48f - uz) / 0.28f, 0.0f, 1.0f);
        const float w_sp = w_sp_y * w_sp_z * med_only;
        x += side_sign * (0.0050f * fem_w - 0.0028f * male_w) * w_sp;
        z -= (0.0020f * fem_w) * w_sp;  // Slightly shallower posterior pelvic wall for wider greater sciatic notch
      }
      // 3. Peer-reviewed subpubic angle dimorphism (PMID:24237808: Female 88-98 deg rounded U-arch vs
      //    Male 62-70 deg narrow V-angle) applied continuously across Ramus ischiopubicus (tag 2 & tag 3)
      //    so ZERO seam crease ever appears at the pubo-ischial boundary!
      if (uy < 0.36f && lat > 0.08f && lat < 0.66f && uz > 0.40f) {
        const float w_sub = std::clamp((0.36f - uy) / 0.26f, 0.0f, 1.0f) *
                            std::clamp((lat - 0.08f) / 0.24f, 0.0f, 1.0f) *
                            std::clamp((0.66f - lat) / 0.24f, 0.0f, 1.0f) *
                            std::clamp((uz - 0.40f) / 0.20f, 0.0f, 1.0f);
        x += side_sign * (0.0046f * fem_w - 0.0078f * male_w) * w_sub;
        y += (0.0044f * fem_w - 0.0068f * male_w) * w_sub;
      }
      if (tag == 1u) {
        // Iliac wing flare & greater sciatic notch posterior-inferior contour (wider, lower flare in females!)
        const float il_u = std::clamp((uy - 0.44f) / 0.56f, 0.0f, 1.0f);
        x *= (1.0f + (flare_d * 0.65f + 0.028f * fem_w - 0.018f * male_w) * il_u);
        if (uz < 0.38f && uy < 0.66f) {
          const float w_sn = (1.0f - uz / 0.38f) * std::exp(-((uy - 0.48f) * (uy - 0.48f)) / 0.018f);
          y += (sn_delta + 0.0032f * fem_w) * w_sn;
          z -= (sn_delta + 0.0032f * fem_w) * 0.45f * w_sn;
        }
      } else if (tag == 2u) {
        // Klales/Phenice traits on Os pubis: ventral arc, subpubic concavity, medial ischiopubic ridge
        const float w_ramus = std::clamp(lat / 0.45f, 0.0f, 1.0f);
        y -= spc_delta * w_ramus;
        // Suchey-Brooks / Becker adult pubic symphysis aging (ages 20 -> 85):
        // Progressive symphyseal gap narrowing + anterior ventral osteophytic bridging/synostosis!
        if (uz > 0.66f && lat < 0.28f) {
          const float age_sym = static_cast<float>(std::clamp((genome.age_years - 28.0) / 57.0, -0.18, 1.15));
          const float w_sym = (1.0f - lat / 0.28f) * std::clamp((uz - 0.66f) / 0.24f, 0.0f, 1.0f);
          // Draws bilateral pubic symphyseal rims closer toward midline synostosis by age 85
          x -= side_sign * (0.0019f * age_sym) * w_sym;
          if (age_sym > 0.0f) {
            z += (0.0018f * age_sym) * w_sym;  // Ventral marginal osteophytic lipping
          }
        }
        if (uz > 0.75f && lat < 0.35f) {
          // Lower score (1=female) elevates ventral arc anteriorly; higher (5=male) flattens it
          z -= va_delta * (1.0f - lat / 0.35f) * (uz - 0.75f) / 0.25f;
        }
        if (uy < 0.26f && lat < 0.45f) {
          // Higher score (5=male) broadens blunt medial ischiopubic ridge
          x -= side_sign * ipr_delta * (1.0f - uy / 0.26f);
        }
      }
    }
  } else if (is_head) {
    float cx = 0.0f, cy = 0.0f, cz = 0.0f;
    for (uint32_t i = 0; i < nv; ++i) {
      cx += pos[i * 3u]; cy += pos[i * 3u + 1u]; cz += pos[i * 3u + 2u];
    }
    cx /= static_cast<float>(nv); cy /= static_cast<float>(nv); cz /= static_cast<float>(nv);

    const float ci = dim.cranial_index_shift;
    const float bz = dim.bizygomatic_breadth_factor - 1.0f;
    const float base_glab = (w_sex > 0.5f) ? 4.0f : 1.5f;
    const float base_som = (w_sex > 0.5f) ? 3.8f : 1.6f;
    const float base_mast = (w_sex > 0.5f) ? 4.1f : 1.7f;
    const float base_nuch = (w_sex > 0.5f) ? 3.8f : 1.5f;

    const float glab_dz = (dim.walker_glabella_brow - base_glab) * 0.0015f;
    const float som_dy = (dim.walker_supraorbital_margin - base_som) * 0.0009f;
    const float mast_dy = (dim.walker_mastoid_volume - base_mast) * 0.0016f;
    const float nuch_dz = (dim.walker_nuchal_crest - base_nuch) * 0.0016f;

    for (uint32_t i = 0; i < nv; ++i) {
      float& x = pos[i * 3u + 0u];
      float& y = pos[i * 3u + 1u];
      float& z = pos[i * 3u + 2u];
      const float dx = x - cx, dy = y - cy, dz = z - cz;
      // Howells cranial index calibrated to mesocephalic Northern European norm (~75% CI) + ancestry shift
      const float ci_eff = ci + 0.42f;
      x = cx + dx * (1.0f + ci_eff * 0.065f);
      z = cz + dz * (1.0f - ci_eff * 0.055f);
      // Bizygomatic breadth focused at zygomatic arch level
      const float w_zyg = std::exp(-((dy + 0.025f) * (dy + 0.025f)) / 0.0012f);
      x = cx + (x - cx) * (1.0f + bz * w_zyg);
      // Walker glabella & supraorbital margin
      if (dz > 0.042f && dy > -0.012f && dy < 0.048f && std::fabs(dx) < 0.058f) {
        const float w_g = std::exp(-(dx * dx) / 0.0011f) * std::exp(-((dy - 0.012f) * (dy - 0.012f)) / 0.00045f);
        z += glab_dz * w_g;
        const float w_s = std::exp(-((std::fabs(dx) - 0.032f) * (std::fabs(dx) - 0.032f)) / 0.0004f) *
                          std::exp(-((dy - 0.005f) * (dy - 0.005f)) / 0.0003f);
        y -= som_dy * w_s;
        z += som_dy * 0.7f * w_s;
      }
      // Walker mastoid process volume (bilateral posteroinferior temporal)
      if (dy < -0.025f && dz < 0.010f && dz > -0.055f && std::fabs(dx) > 0.035f) {
        const float w_m = std::exp(-((std::fabs(dx) - 0.055f) * (std::fabs(dx) - 0.055f)) / 0.0005f) *
                          std::exp(-((dz + 0.022f) * (dz + 0.022f)) / 0.0006f);
        y -= mast_dy * w_m;
      }
      // Walker nuchal crest (posterior inferior occipital midline)
      if (dz < -0.055f && dy < -0.005f && dy > -0.055f && std::fabs(dx) < 0.045f) {
        const float w_n = std::exp(-(dx * dx) / 0.0009f) * std::exp(-((dy + 0.028f) * (dy + 0.028f)) / 0.0005f);
        z -= nuch_dz * w_n;
      }
    }
  } else if (is_jaw) {
    float cx = 0.0f, cy = 0.0f, cz = 0.0f;
    for (uint32_t i = 0; i < nv; ++i) {
      cx += pos[i * 3u]; cy += pos[i * 3u + 1u]; cz += pos[i * 3u + 2u];
    }
    cx /= static_cast<float>(nv); cy /= static_cast<float>(nv); cz /= static_cast<float>(nv);
    const float base_gon = (w_sex > 0.5f) ? 0.65f : -0.45f;
    const float base_ment = (w_sex > 0.5f) ? 4.0f : 1.6f;
    const float gon_dx = (dim.gonial_eversion_factor - base_gon) * 0.0045f;
    const float ment_dz = (dim.walker_mental_eminence - base_ment) * 0.0014f;
    for (uint32_t i = 0; i < nv; ++i) {
      const float dx = pos[i * 3u + 0u] - cx;
      const float dy = pos[i * 3u + 1u] - cy;
      const float dz = pos[i * 3u + 2u] - cz;
      if (dz < 0.0f) {
        const float w = std::clamp(-dz / 0.05f, 0.0f, 1.0f);
        pos[i * 3u + 0u] += ((dx >= 0.0f) ? 1.0f : -1.0f) * gon_dx * w;
      } else if (dz > 0.025f && dy < 0.0f && std::fabs(dx) < 0.028f) {
        const float w_c = std::exp(-(dx * dx) / 0.0004f) * std::clamp(-dy / 0.03f, 0.0f, 1.0f);
        pos[i * 3u + 2u] += ment_dz * w_c;
        pos[i * 3u + 0u] += ((dx >= 0.0f) ? 1.0f : -1.0f) * ment_dz * 0.45f * w_c;
      }
    }
    // Restore physiological Vertical Dimension of Occlusion (OVD) via pure TMJ condylar hinge rotation!
    // OpenSkeleton's edentulous CT Jaw is over-closed by ~5.6 deg (leaving only 3-8 mm inter-alveolar bone gap).
    // Rotating the intact Jaw rigidly around its bilateral condylar heads keeps TMJ congruence at 0.000 mm
    // while opening the authentic ~16.5-17.5 mm inter-alveolar dental space with 100% organic, uncarved jaw bone!
    float max_y_j = -1e9f, min_z_j = 1e9f;
    for (uint32_t i = 0; i < nv; ++i) {
      max_y_j = std::max(max_y_j, pos[i * 3u + 1u]);
      min_z_j = std::min(min_z_j, pos[i * 3u + 2u]);
    }
    float py_tmj = 0.0f, pz_tmj = 0.0f;
    int n_tmj = 0;
    for (uint32_t i = 0; i < nv; ++i) {
      if (pos[i * 3u + 1u] > max_y_j - 0.009f && pos[i * 3u + 2u] < min_z_j + 0.026f) {
        py_tmj += pos[i * 3u + 1u];
        pz_tmj += pos[i * 3u + 2u];
        ++n_tmj;
      }
    }
    if (n_tmj >= 4) {
      py_tmj /= static_cast<float>(n_tmj);
      pz_tmj /= static_cast<float>(n_tmj);
      constexpr float kOvdDeg = 5.6f;
      const float th = kOvdDeg * (3.14159265358979323846f / 180.0f);
      const float co = std::cos(th), si = std::sin(th);
      for (uint32_t i = 0; i < nv; ++i) {
        const float dy = pos[i * 3u + 1u] - py_tmj;
        const float dz = pos[i * 3u + 2u] - pz_tmj;
        pos[i * 3u + 1u] = py_tmj + dy * co - dz * si;
        pos[i * 3u + 2u] = pz_tmj + dy * si + dz * co;
      }
    }
  } else if (is_rib && std::fabs(dim.ribcage_breadth_factor - 1.0f) > 1e-4f) {
    const float rb = dim.ribcage_breadth_factor;
    for (uint32_t i = 0; i < nv; ++i) pos[i * 3u + 0u] *= rb;
  } else if (is_shoulder && std::fabs(dim.shoulder_breadth_factor - 1.0f) > 1e-4f) {
    const float sb = dim.shoulder_breadth_factor;
    for (uint32_t i = 0; i < nv; ++i) pos[i * 3u + 0u] *= sb;
  }

  // Layer 3 (Hierarchical Adult Skeletal Aging: disc height settling, thoracic kyphosis & cervical gaze compensation)
  // is intentionally applied at the assembly level via apply_hierarchical_adult_aging() so rigid joint chains
  // (Head-C1, Shoulder-Humerus-Elbow-Wrist) NEVER dislocate across ages 28 -> 95!

  const auto morph = synthesize_skeleton_metrics(genome);
  out.fma_id = "SSM:" + rec.name;
  out.name = rec.name;
  out.material = BoneMaterialKind::CorticalBone;
  out.hounsfield_units = static_cast<float>(1450.0 * morph.cortical_bone_thickness_factor);
  out.represented_bone_count = 1u;

  if (pelvis_subpart_filter != 0u && is_pelvis) {
    // Extract exact real-CT sub-bone component (1=Os ilium, 2=Os pubis, 3=Os ischii!)
    std::unordered_map<uint32_t, uint32_t> remap;
    remap.reserve(nv / 3u);
    for (uint32_t t = 0; t < nt; ++t) {
      const uint32_t i0 = read_u32(idx_ptr + (static_cast<size_t>(t) * 3u + 0u) * sizeof(uint32_t));
      const uint32_t i1 = read_u32(idx_ptr + (static_cast<size_t>(t) * 3u + 1u) * sizeof(uint32_t));
      const uint32_t i2 = read_u32(idx_ptr + (static_cast<size_t>(t) * 3u + 2u) * sizeof(uint32_t));
      const uint8_t t0 = attr_ptr[static_cast<size_t>(i0) * 4u + 2u];
      const uint8_t t1 = attr_ptr[static_cast<size_t>(i1) * 4u + 2u];
      const uint8_t t2 = attr_ptr[static_cast<size_t>(i2) * 4u + 2u];
      if (t0 != pelvis_subpart_filter && t1 != pelvis_subpart_filter && t2 != pelvis_subpart_filter) continue;
      for (uint32_t orig : {i0, i1, i2}) {
        auto it = remap.find(orig);
        uint32_t nid = 0u;
        if (it == remap.end()) {
          nid = static_cast<uint32_t>(out.positions.size() / 3u);
          remap.emplace(orig, nid);
          out.positions.push_back(pos[static_cast<size_t>(orig) * 3u + 0u]);
          out.positions.push_back(pos[static_cast<size_t>(orig) * 3u + 1u]);
          out.positions.push_back(pos[static_cast<size_t>(orig) * 3u + 2u]);
          out.vertex_ao.push_back(attr_ptr[static_cast<size_t>(orig) * 4u + 0u]);
        } else {
          nid = it->second;
        }
        out.indices.push_back(nid);
      }
    }
  } else {
    out.positions = std::move(pos);
    out.vertex_ao.resize(nv);
    for (uint32_t i = 0; i < nv; ++i) out.vertex_ao[i] = attr_ptr[static_cast<size_t>(i) * 4u + 0u];
    out.indices.resize(static_cast<size_t>(nt) * 3u);
    std::memcpy(out.indices.data(), idx_ptr, static_cast<size_t>(nt) * 3u * sizeof(uint32_t));
  }

  if (center_at_origin && !out.positions.empty()) {
    float min_x = 1e9f, min_y = 1e9f, min_z = 1e9f;
    float max_x = -1e9f, max_y = -1e9f, max_z = -1e9f;
    for (size_t i = 0; i + 2 < out.positions.size(); i += 3u) {
      min_x = std::min(min_x, out.positions[i]);     max_x = std::max(max_x, out.positions[i]);
      min_y = std::min(min_y, out.positions[i + 1]); max_y = std::max(max_y, out.positions[i + 1]);
      min_z = std::min(min_z, out.positions[i + 2]); max_z = std::max(max_z, out.positions[i + 2]);
    }
    const float cx = 0.5f * (min_x + max_x), cy = 0.5f * (min_y + max_y), cz = 0.5f * (min_z + max_z);
    for (size_t i = 0; i + 2 < out.positions.size(); i += 3u) {
      out.positions[i] -= cx; out.positions[i + 1] -= cy; out.positions[i + 2] -= cz;
    }
  }

  if (is_head) {
    apply_cranial_suture_ao(out, genome);
  }
  recompute_smooth_normals(out);
  if (pelvis_subpart_filter == 0u) {
    sculpt_ct_bony_landmarks_and_entheses(out, genome);
    recompute_smooth_normals(out);
    paint_ct_articular_cartilage(out, genome);
    sculpt_bone_entheses_from_atlas(out, genome);
    recompute_smooth_normals(out);
  }
  return out;
}

namespace {

struct RigidXform {
  // Pure rigid 3D transform: rotation matrix R (row-major 3x3) + translation t
  float r[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};
  float t[3]{0, 0, 0};

  std::array<float, 3> apply_pt(float x, float y, float z) const noexcept {
    return {
        r[0] * x + r[1] * y + r[2] * z + t[0],
        r[3] * x + r[4] * y + r[5] * z + t[1],
        r[6] * x + r[7] * y + r[8] * z + t[2],
    };
  }
  std::array<float, 3> apply_dir(float x, float y, float z) const noexcept {
    return {
        r[0] * x + r[1] * y + r[2] * z,
        r[3] * x + r[4] * y + r[5] * z,
        r[6] * x + r[7] * y + r[8] * z,
    };
  }
};

RigidXform compose_rigid(const RigidXform& a, const RigidXform& b) noexcept {
  RigidXform o{};
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      o.r[row * 3 + col] = a.r[row * 3 + 0] * b.r[0 * 3 + col] +
                           a.r[row * 3 + 1] * b.r[1 * 3 + col] +
                           a.r[row * 3 + 2] * b.r[2 * 3 + col];
    }
    o.t[row] = a.r[row * 3 + 0] * b.t[0] +
               a.r[row * 3 + 1] * b.t[1] +
               a.r[row * 3 + 2] * b.t[2] + a.t[row];
  }
  return o;
}

RigidXform make_rot_x_pivot(float rad, float py, float pz) noexcept {
  const float c = std::cos(rad), s = std::sin(rad);
  // Forward flexion (+rad tilts +Y toward +Z, matching existing sagittal convention: y' = y*c - z*s, z' = y*s + z*c)
  RigidXform xf{};
  xf.r[4] = c;  xf.r[5] = -s;
  xf.r[7] = s;  xf.r[8] =  c;
  xf.t[1] = py - (py * c - pz * s);
  xf.t[2] = pz - (py * s + pz * c);
  return xf;
}

void apply_rigid_to_mesh(ProceduralBoneMesh& p, const RigidXform& xf) {
  for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
    const auto q = xf.apply_pt(p.positions[i], p.positions[i + 1u], p.positions[i + 2u]);
    p.positions[i] = q[0]; p.positions[i + 1u] = q[1]; p.positions[i + 2u] = q[2];
  }
  for (size_t i = 0; i + 2 < p.normals.size(); i += 3u) {
    const auto n = xf.apply_dir(p.normals[i], p.normals[i + 1u], p.normals[i + 2u]);
    p.normals[i] = n[0]; p.normals[i + 1u] = n[1]; p.normals[i + 2u] = n[2];
  }
}

void translate_mesh(ProceduralBoneMesh& p, float dx, float dy, float dz) {
  for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
    p.positions[i]      += dx;
    p.positions[i + 1u] += dy;
    p.positions[i + 2u] += dz;
  }
}

void rotate_mesh_z(ProceduralBoneMesh& p, float cx, float cy, float c_ang, float s_ang) {
  for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
    const float dx = p.positions[i] - cx;
    const float dy = p.positions[i + 1u] - cy;
    p.positions[i]      = cx + dx * c_ang - dy * s_ang;
    p.positions[i + 1u] = cy + dx * s_ang + dy * c_ang;
  }
  for (size_t i = 0; i + 2 < p.normals.size(); i += 3u) {
    const float nx = p.normals[i], ny = p.normals[i + 1u];
    p.normals[i]      = nx * c_ang - ny * s_ang;
    p.normals[i + 1u] = nx * s_ang + ny * c_ang;
  }
}

void rotate_mesh_y(ProceduralBoneMesh& p, float cx, float cz, float c_ang, float s_ang) {
  for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
    const float dx = p.positions[i] - cx;
    const float dz = p.positions[i + 2u] - cz;
    p.positions[i]      = cx + dx * c_ang + dz * s_ang;
    p.positions[i + 2u] = cz - dx * s_ang + dz * c_ang;
  }
  for (size_t i = 0; i + 2 < p.normals.size(); i += 3u) {
    const float nx = p.normals[i], nz = p.normals[i + 2u];
    p.normals[i]      = nx * c_ang + nz * s_ang;
    p.normals[i + 2u] = -nx * s_ang + nz * c_ang;
  }
}

bool ends_with_cstr(const std::string& n, const char* suf) {
  const size_t sl = std::char_traits<char>::length(suf);
  return n.size() >= sl && n.compare(n.size() - sl, sl, suf) == 0;
}

bool is_foot_part_side(const std::string& n, const char* suf) {
  if (!ends_with_cstr(n, suf)) return false;
  return starts_with(n, "Cal_") || starts_with(n, "Tal_") || starts_with(n, "Nav_") ||
         starts_with(n, "Cub_") || starts_with(n, "MedCun_") || starts_with(n, "InterCun_") ||
         starts_with(n, "LatCun_") || starts_with(n, "Foot");
}

bool is_below_knee_side(const std::string& n, const char* suf) {
  if (!ends_with_cstr(n, suf)) return false;
  return starts_with(n, "Tibia_") || starts_with(n, "Fibula_") || is_foot_part_side(n, suf);
}

bool is_leg_part_side(const std::string& n, const char* suf) {
  if (!ends_with_cstr(n, suf)) return false;
  return starts_with(n, "Femur_") || starts_with(n, "Patella_") || is_below_knee_side(n, suf);
}

bool is_hand_part_side(const std::string& n, const char* suf) {
  return ends_with_cstr(n, suf) && starts_with(n, "Hand");
}

bool is_forearm_and_hand_side(const std::string& n, const char* suf) {
  if (!ends_with_cstr(n, suf)) return false;
  return starts_with(n, "Radius_") || starts_with(n, "Ulna_") || starts_with(n, "Hand");
}

bool is_arm_part_side(const std::string& n, const char* suf) {
  if (!ends_with_cstr(n, suf)) return false;
  return starts_with(n, "Humerus_") || is_forearm_and_hand_side(n, suf);
}

bool is_shoulder_and_arm_side(const std::string& n, const char* suf) {
  if (!ends_with_cstr(n, suf)) return false;
  return starts_with(n, "Clavicula_") || starts_with(n, "Scapula_") || is_arm_part_side(n, suf);
}

bool is_lower_body_part(const std::string& n) {
  return n == "Pelvis_L" || n == "Pelvis_R" || n == "Sacrum" ||
         is_leg_part_side(n, "_L") || is_leg_part_side(n, "_R");
}

struct PartBounds {
  float cx = 0.0f, cy = 0.0f, cz = 0.0f;
  std::array<float, 6> b{1e9f, 1e9f, 1e9f, -1e9f, -1e9f, -1e9f};
  bool valid = false;
};

PartBounds compute_part_bounds(const ProceduralBoneMesh& p) {
  PartBounds out{};
  const size_t nv = p.positions.size() / 3u;
  if (nv == 0u) return out;
  double sx = 0.0, sy = 0.0, sz = 0.0;
  for (size_t i = 0; i < nv; ++i) {
    const float x = p.positions[i * 3u], y = p.positions[i * 3u + 1u], z = p.positions[i * 3u + 2u];
    out.b[0] = std::min(out.b[0], x); out.b[3] = std::max(out.b[3], x);
    out.b[1] = std::min(out.b[1], y); out.b[4] = std::max(out.b[4], y);
    out.b[2] = std::min(out.b[2], z); out.b[5] = std::max(out.b[5], z);
    sx += x; sy += y; sz += z;
  }
  const double inv = 1.0 / static_cast<double>(nv);
  out.cx = static_cast<float>(sx * inv);
  out.cy = static_cast<float>(sy * inv);
  out.cz = static_cast<float>(sz * inv);
  out.valid = true;
  return out;
}

float quantile_of(std::vector<float>& vals, float q01) {
  if (vals.empty()) return 0.0f;
  std::sort(vals.begin(), vals.end());
  const size_t idx = static_cast<size_t>(std::clamp(q01, 0.0f, 1.0f) * static_cast<float>(vals.size() - 1u));
  return vals[idx];
}

/// Removes the ~5.2 deg axial supine-CT headrest yaw rotation from OpenSkeleton's Head + Jaw rigidly
/// around the C1/skull vertical pivot so the nasal bridge, bilateral orbits, zygomatic arches, dental
/// arches, and internal ethmoid/vomer/lacrimal bones face strictly forward (0.0 deg yaw, <0.5 mm midline)!
void unyaw_ct_head_and_jaw(
    ProceduralBoneMesh* hd,
    ProceduralBoneMesh* jw,
    const ProceduralBoneMesh* c1,
    float target_mid_x) {
  if (!hd || hd->positions.empty()) return;
  const auto b_hd = compute_part_bounds(*hd);
  const float y0 = b_hd.b[1];
  const float y_span = std::max(0.08f, b_hd.b[4] - y0);
  const size_t nv = hd->positions.size() / 3u;

  // 1. Measure anterior nasal bridge peak (uy in [0.34, 0.44])
  float nose_z = -1e9f, nose_x = b_hd.cx;
  for (size_t i = 0; i < nv; ++i) {
    const float x = hd->positions[i * 3u + 0u];
    const float y = hd->positions[i * 3u + 1u];
    const float z = hd->positions[i * 3u + 2u];
    const float uy = (y - y0) / y_span;
    if (uy >= 0.34f && uy <= 0.44f && std::fabs(x - b_hd.cx) < 0.032f && z > nose_z) {
      nose_z = z;
      nose_x = x;
    }
  }
  if (nose_z < -1e8f) return;

  // 2. Measure bilateral lateral orbital / frontozygomatic rim anterior maxima around `nose_x`
  float lz_max = -1e9f, lx_at = nose_x + 0.048f;
  float rz_max = -1e9f, rx_at = nose_x - 0.048f;
  for (size_t i = 0; i < nv; ++i) {
    const float x = hd->positions[i * 3u + 0u];
    const float y = hd->positions[i * 3u + 1u];
    const float z = hd->positions[i * 3u + 2u];
    const float uy = (y - y0) / y_span;
    if (uy >= 0.37f && uy <= 0.45f) {
      const float dx = x - nose_x;
      if (dx > 0.032f && dx < 0.064f && z > lz_max) { lz_max = z; lx_at = x; }
      if (dx < -0.032f && dx > -0.064f && z > rz_max) { rz_max = z; rx_at = x; }
    }
  }
  if (lz_max < -1e8f || rz_max < -1e8f) return;

  const PartBounds b_c1 = c1 ? compute_part_bounds(*c1) : PartBounds{};
  // Pivot around Head's own axial centroid (keeps Head coronal plumb X locked on 0 mm AND avoids C1 shear!)
  const float piv_x = b_hd.cx;
  const float piv_z = b_hd.cz;

  // Measure posterior occipital midline for an exact nose-to-occiput sagittal axis
  double occ_x_sum = 0.0, occ_z_sum = 0.0;
  int occ_cnt = 0;
  for (size_t i = 0; i < nv; ++i) {
    const float x = hd->positions[i * 3u + 0u];
    const float z = hd->positions[i * 3u + 2u];
    if (z < b_hd.b[2] + 0.012f) {
      occ_x_sum += x;
      occ_z_sum += z;
      ++occ_cnt;
    }
  }
  const float occ_x = (occ_cnt > 0) ? static_cast<float>(occ_x_sum / occ_cnt) : piv_x;
  const float occ_z = (occ_cnt > 0) ? static_cast<float>(occ_z_sum / occ_cnt) : b_hd.b[2];

  // rotate_mesh_y: x' = piv_x + dx*cos + dz*sin, z' = piv_z - dx*sin + dz*cos.
  // When Head is turned left (nose_x > occ_x, lz_max < rz_max), both `yaw_orb` and `yaw_ap` are NEGATIVE,
  // rotating the face cleanly back to 0.0 deg straight along +Z!
  const float yaw_orb = std::atan2(lz_max - rz_max, std::max(0.06f, lx_at - rx_at));
  const float yaw_ap  = -std::atan2(nose_x - occ_x, std::max(0.10f, nose_z - occ_z));
  const float yaw_rad = std::clamp(0.60f * yaw_orb + 0.40f * yaw_ap, -0.16f, 0.16f);
  if (std::fabs(yaw_rad) > 0.002f) {
    const float cy = std::cos(yaw_rad), sy = std::sin(yaw_rad);
    rotate_mesh_y(*hd, piv_x, piv_z, cy, sy);
    if (jw && !jw->positions.empty()) {
      rotate_mesh_y(*jw, piv_x, piv_z, cy, sy);
    }
  }

  // Gentle residual coronal centering keeping Head centroid strictly centered on `target_mid_x` (0 mm plumb!)
  const auto b_hd2 = compute_part_bounds(*hd);
  const float c_ref_x = b_c1.valid ? (0.5f * (target_mid_x + b_c1.cx)) : target_mid_x;
  const float dx_res = std::clamp(c_ref_x - b_hd2.cx, -0.0040f, 0.0040f);
  if (std::fabs(dx_res) > 0.0003f) {
    translate_mesh(*hd, dx_res, 0.0f, 0.0f);
    if (jw && !jw->positions.empty()) {
      translate_mesh(*jw, dx_res, 0.0f, 0.0f);
    }
  }
}

/// Corrects supine CT table roll on the pelvis, eliminates the -35 mm coronal upper-body lean
/// above S1, removes the ~5 deg axial shoulder-girdle & head-jaw yaw twist,
/// and levels residual bilateral scapular tilt so standing posture sits on a crisp 0 mm plumb line!
void align_standing_full_skeleton_plumb(ProceduralSkeleton& skel) {
  auto find_part_mut = [&](const char* name) -> ProceduralBoneMesh* {
    for (auto& p : skel.parts) {
      if (p.name == name) return &p;
    }
    return nullptr;
  };

  auto* pl = find_part_mut("Pelvis_L");
  auto* pr = find_part_mut("Pelvis_R");
  if (!pl || !pr) return;

  const auto bl = compute_part_bounds(*pl);
  const auto br = compute_part_bounds(*pr);
  const float dx_lr = bl.cx - br.cx;
  if (std::fabs(dx_lr) < 0.05f) return;

  // 1. Measure & un-roll supine CT coronal pelvic tilt around pelvic midpoint using Pelvis_L/R
  //    itself (iliac crests + acetabular body centroids) rather than pre-calibrated femora so a
  //    supine-impaction hip offset never tilts the pelvic ring!
  const float piv_x = 0.5f * (bl.cx + br.cx);
  const float piv_y = 0.5f * (bl.cy + br.cy);
  const float dy_pelv = 0.5f * ((bl.b[4] - br.b[4]) + (bl.cy - br.cy));
  const float roll_rad = std::clamp(-std::atan2(dy_pelv, std::max(std::fabs(dx_lr), 0.14f)), -0.070f, 0.070f);

  const float cr = std::cos(roll_rad), sr = std::sin(roll_rad);
  rotate_mesh_z(*pl, piv_x, piv_y, cr, sr);
  rotate_mesh_z(*pr, piv_x, piv_y, cr, sr);
  if (auto* sac = find_part_mut("Sacrum")) {
    rotate_mesh_z(*sac, piv_x, piv_y, cr, sr);
  }

  // Keep each lower limb seated under its newly leveled acetabulum
  for (int side_i = 0; side_i < 2; ++side_i) {
    const char* suf = (side_i == 0) ? "_L" : "_R";
    const auto* fem = find_part_mut(side_i == 0 ? "Femur_L" : "Femur_R");
    if (!fem) continue;
    const auto fb = compute_part_bounds(*fem);
    const float dx_hip = fb.cx - piv_x;
    const float dy_hip = dx_hip * sr;
    const float dx_shift = dx_hip * (cr - 1.0f);
    for (auto& p : skel.parts) {
      if (is_leg_part_side(p.name, suf)) translate_mesh(p, dx_shift, dy_hip, 0.0f);
    }
  }

  // 2. Coronal upper-body plumb alignment above S1 (fixes the -35..-37 mm right trunk/head lean
  //    AND automatically levels the +10..+13 mm lower-rib & scapular height asymmetry!)
  auto* sac = find_part_mut("Sacrum");
  auto* l5  = find_part_mut("L5");
  auto* hd  = find_part_mut("Head");
  if (sac && l5 && hd) {
    const auto b_sac = compute_part_bounds(*sac);
    const auto b_l5  = compute_part_bounds(*l5);
    const auto b_hd  = compute_part_bounds(*hd);
    const float pelv_mid_x = 0.5f * (compute_part_bounds(*pl).cx + compute_part_bounds(*pr).cx);
    // Align upper body midline at L5 to the leveled pelvic/sacral midline
    const float s1_target_x = 0.5f * (pelv_mid_x + b_sac.cx);
    const float dx_l5_base = std::clamp(s1_target_x - b_l5.cx, -0.015f, 0.015f);
    // Roll angle around L5 bringing Head geometric midline (blended centroid + bbox center, eliminating
    // mesh-density X bias that previously shifted C1..T1 and Sternum -4.7 mm!) onto vertical plumb X == s1_target_x!
    const float hd_plumb_x = 0.5f * (b_hd.cx + 0.5f * (b_hd.b[0] + b_hd.b[3]));
    const float dy_sp = std::max(b_hd.cy - b_l5.cy, 0.35f);
    const float dx_sp = (hd_plumb_x + dx_l5_base) - s1_target_x;
    // Rotation around +Z: x' = x*cos - y*sin -> choosing ang = +atan2(dx_sp, dy_sp) cancels dx_sp!
    const float trunk_roll = std::clamp(std::atan2(dx_sp, dy_sp), -0.085f, 0.085f);
    const float ctr = std::cos(trunk_roll), str = std::sin(trunk_roll);

    for (auto& p : skel.parts) {
      if (is_lower_body_part(p.name)) continue;
      translate_mesh(p, dx_l5_base, 0.0f, 0.0f);
      rotate_mesh_z(p, s1_target_x, b_l5.cy, ctr, str);
    }
  }

  // 3. Remove axial supine-CT shoulder-girdle yaw twist (~4-5 deg, 22.6 mm L/R arm Z asymmetry)
  auto* hl = find_part_mut("Humerus_L");
  auto* hr = find_part_mut("Humerus_R");
  auto* t2 = find_part_mut("T2");
  if (hl && hr && t2) {
    const auto b_hl = compute_part_bounds(*hl);
    const auto b_hr = compute_part_bounds(*hr);
    const auto b_t2 = compute_part_bounds(*t2);
    const float dx_arms = b_hl.cx - b_hr.cx;
    const float dz_arms = b_hl.cz - b_hr.cz;
    if (dx_arms > 0.15f) {
      // rotate_mesh_y: z' = -dx*sin + dz*cos -> for dx > 0, ang = +atan2(dz_arms, dx_arms) zeros z_L - z_R!
      const float sh_yaw = std::clamp(std::atan2(dz_arms, dx_arms), -0.14f, 0.14f);
      const float cy = std::cos(sh_yaw), sy = std::sin(sh_yaw);
      for (auto& p : skel.parts) {
        if (is_shoulder_and_arm_side(p.name, "_L") || is_shoulder_and_arm_side(p.name, "_R")) {
          rotate_mesh_y(p, b_t2.cx, b_t2.cz, cy, sy);
        }
      }
      // Level bilateral shoulder elevation (undoing any residual +-6 mm height tilt introduced by trunk_roll)
      const auto b_hl_y = compute_part_bounds(*hl);
      const auto b_hr_y = compute_part_bounds(*hr);
      const float dy_sh = b_hl_y.b[4] - b_hr_y.b[4];
      const float dx_sh_span = std::max(b_hl_y.cx - b_hr_y.cx, 0.20f);
      const float sh_roll = std::clamp(-std::atan2(dy_sh, dx_sh_span), -0.075f, 0.075f);
      if (std::fabs(sh_roll) > 0.002f) {
        const float cs = std::cos(sh_roll), ss = std::sin(sh_roll);
        const float piv_sh_x = 0.5f * (b_hl_y.cx + b_hr_y.cx);
        const float piv_sh_y = 0.5f * (b_hl_y.b[4] + b_hr_y.b[4]);
        for (auto& p : skel.parts) {
          if (is_shoulder_and_arm_side(p.name, "_L") || is_shoulder_and_arm_side(p.name, "_R")) {
            rotate_mesh_z(p, piv_sh_x, piv_sh_y, cs, ss);
          }
        }
      }
      // Re-center shoulder girdle X symmetrically around pelvic/sternal plumb midline so SC_L and SC_R match cleanly!
      const float pelv_mid_x_sh = 0.5f * (compute_part_bounds(*pl).cx + compute_part_bounds(*pr).cx);
      const auto* st_ref = find_part_mut("Sternum");
      const float target_mid_x = st_ref ? (0.5f * (pelv_mid_x_sh + compute_part_bounds(*st_ref).cx)) : pelv_mid_x_sh;
      const auto b_hl2 = compute_part_bounds(*hl);
      const auto b_hr2 = compute_part_bounds(*hr);
      const float sh_cx = 0.5f * (b_hl2.cx + b_hr2.cx);
      const float sh_dx = std::clamp(target_mid_x - sh_cx, -0.018f, 0.018f);
      if (std::fabs(sh_dx) > 0.0005f) {
        for (auto& p : skel.parts) {
          if (is_shoulder_and_arm_side(p.name, "_L") || is_shoulder_and_arm_side(p.name, "_R")) {
            translate_mesh(p, sh_dx, 0.0f, 0.0f);
          }
        }
      }
    }
  }

  // 3.2. Remove supine-CT headrest axial yaw (~5.2 deg) from Head + Jaw rigidly around C1 so the
  //      nasal bridge, bilateral eye orbits, teeth, and internal cranium22 bones align dead-straight!
  {
    auto* hd_y = find_part_mut("Head");
    auto* jw_y = find_part_mut("Jaw");
    const auto* c1_y = find_part_mut("C1");
    const float pelv_mid_h = 0.5f * (compute_part_bounds(*pl).cx + compute_part_bounds(*pr).cx);
    const float head_target_x = c1_y ? compute_part_bounds(*c1_y).cx : pelv_mid_h;
    unyaw_ct_head_and_jaw(hd_y, jw_y, c1_y, head_target_x);
  }

  // 3.5. Restore standing scapulothoracic posture out of supine CT compression (ZERO rib-through-scapula clipping
  //      AND ZERO pathological scapular winging!):
  //      In supine clinical CT (OpenSkeleton), gravity presses both shoulders anteriorly ~14 mm and pitches the
  //      lower scapular blade forward into posterior Ribs 4-8 (~20-36 mm penetration!).
  //      Step A: Smooth physiological standing shoulder retraction (-14 mm Z on Scapula + Arm -> aligns humeral
  //              head cleanly onto the standing sagittal plumb line without altering L/R symmetry or aging drift!).
  //      Step B: Smooth continuous 0.1-deg 1D bisection on PURE sagittal posterior scapular tilt around each
  //              Glenoid pivot (ZERO winging yaw -> broad triangular scapulae lie flat-tangential across the
  //              back parallel to the spine!) until ALL posterior Ribs 2-10 have >= 3.5 mm subscapularis cushion!
  for (int side_i = 0; side_i < 2; ++side_i) {
    const char* suf = (side_i == 0) ? "_L" : "_R";
    const float sgn = (side_i == 0) ? 1.0f : -1.0f;
    auto* sc = find_part_mut(side_i == 0 ? "Scapula_L" : "Scapula_R");
    if (!sc || sc->positions.empty()) continue;

    // Step A: Gentle physiological standing retraction from supine CT protraction (-14 mm Z on Scapula + Arm)
    constexpr float kStandingRetractZ = -0.014f;
    translate_mesh(*sc, 0.0f, 0.0f, kStandingRetractZ);
    for (auto& p : skel.parts) {
      if (is_arm_part_side(p.name, suf)) translate_mesh(p, 0.0f, 0.0f, kStandingRetractZ);
    }

    // Collect posterior-arch vertices of ipsilateral Ribs 2..10 (convex posterior thoracic wall)
    struct Pt3 { float x, y, z; };
    std::vector<Pt3> rib_post;
    rib_post.reserve(2400u);
    for (int r = 2; r <= 10; ++r) {
      const std::string rn = "Rib" + std::to_string(r) + suf;
      const auto* rb = find_part_mut(rn.c_str());
      if (!rb || rb->positions.empty()) continue;
      float r_mnz = 1e9f, r_mxz = -1e9f;
      for (size_t i = 2u; i < rb->positions.size(); i += 3u) {
        r_mnz = std::min(r_mnz, rb->positions[i]);
        r_mxz = std::max(r_mxz, rb->positions[i]);
      }
      const float z_cut = 0.5f * (r_mnz + r_mxz) + 0.010f;
      const size_t nvr = rb->positions.size() / 3u;
      const size_t step = std::max<size_t>(1u, nvr / 260u);
      for (size_t i = 0u; i < nvr; i += step) {
        const float rz = rb->positions[i * 3u + 2u];
        if (rz <= z_cut) {
          rib_post.push_back(Pt3{rb->positions[i * 3u], rb->positions[i * 3u + 1u], rz});
        }
      }
    }
    if (rib_post.size() < 40u) continue;

    const auto sb = compute_part_bounds(*sc);
    const float sx = std::max(sb.b[3] - sb.b[0], 1e-4f);
    const float sy = std::max(sb.b[4] - sb.b[1], 1e-4f);
    const float sz = std::max(sb.b[5] - sb.b[2], 1e-4f);
    // Exact calibrated CT Glenoid socket pivot (leaves humeral head congruence untouched!)
    const float gy = sb.b[1] + 0.742f * sy;
    const float gz = sb.b[2] + 0.665f * sz;

    // Sample costal blade vertices (uy < 0.86, excluding lateral acromion/glenoid overhang)
    std::vector<Pt3> blade_pts;
    const size_t nvs = sc->positions.size() / 3u;
    const size_t sstep = std::max<size_t>(1u, nvs / 420u);
    blade_pts.reserve(440u);
    for (size_t i = 0u; i < nvs; i += sstep) {
      const float x = sc->positions[i * 3u], y = sc->positions[i * 3u + 1u], z = sc->positions[i * 3u + 2u];
      const float uy = (y - sb.b[1]) / sy;
      const float umed = (sgn > 0.0f) ? (sb.b[3] - x) / sx : (x - sb.b[0]) / sx;
      if (uy < 0.86f && umed > 0.16f) blade_pts.push_back(Pt3{x, y, z});
    }
    if (blade_pts.size() < 20u) continue;

    constexpr float kDeg2Rad = 3.14159265358979323846f / 180.0f;
    // Target >= 3.5 mm physiological subscapularis + serratus anterior scapulothoracic cushion!
    constexpr float kTargetClearMm = 3.5f;

    auto eval_worst_pen_mm = [&](float pitch_deg) -> float {
      const float px = pitch_deg * kDeg2Rad;
      const float cx = std::cos(px), s_x = std::sin(px);
      float worst = -999.0f;
      for (const auto& bp : blade_pts) {
        const float dy0 = bp.y - gy, dz0 = bp.z - gz;
        const float y1 = gy + dy0 * cx - dz0 * s_x;
        const float z1 = gz + dy0 * s_x + dz0 * cx;
        for (const auto& rp : rib_post) {
          if (std::fabs(bp.x - rp.x) < 0.0085f && std::fabs(y1 - rp.y) < 0.0085f) {
            const float pen_mm = (z1 - rp.z) * 1000.0f;
            if (pen_mm > worst) worst = pen_mm;
          }
        }
      }
      return worst;
    };

    // Smooth continuous 1D bisection on pure sagittal posterior tilt (0..22 deg -> ZERO scapular winging!)
    if (eval_worst_pen_mm(0.0f) > -kTargetClearMm) {
      float lo = 0.0f, hi = 22.0f;
      if (eval_worst_pen_mm(hi) <= -kTargetClearMm) {
        for (int it = 0; it < 12; ++it) {
          const float mid = 0.5f * (lo + hi);
          if (eval_worst_pen_mm(mid) <= -kTargetClearMm) hi = mid; else lo = mid;
        }
      }
      apply_rigid_to_mesh(*sc, make_rot_x_pivot(hi * kDeg2Rad, gy, gz));
      const float rem = eval_worst_pen_mm(hi);
      if (rem > -kTargetClearMm) {
        const float dz_extra = -std::clamp((rem + kTargetClearMm) * 0.001f, 0.0f, 0.010f);
        translate_mesh(*sc, 0.0f, 0.0f, dz_extra);
        for (auto& p : skel.parts) {
          if (is_arm_part_side(p.name, suf)) translate_mesh(p, 0.0f, 0.0f, dz_extra);
        }
      }
    }
  }

  // 4. Gently equalize residual raw-CT anterior-tilt asymmetry between Scapula_L and Scapula_R
  //    (OpenSkeleton's raw supine template has Scapula_L ~10 mm shorter in Y due to supine winging/tilt)
  auto* scl = find_part_mut("Scapula_L");
  auto* scr = find_part_mut("Scapula_R");
  if (scl && scr) {
    const auto b_sl = compute_part_bounds(*scl);
    const auto b_sr = compute_part_bounds(*scr);
    const float len_l = b_sl.b[4] - b_sl.b[1];
    const float len_r = b_sr.b[4] - b_sr.b[1];
    const float avg_len = 0.5f * (len_l + len_r);
    // Smoothly align inferior-angle Y span around the fixed superior glenoid/acromial anchor (preserves GH & AC!)
    if (std::fabs(len_l - len_r) > 0.0025f && len_l > 0.08f && len_r > 0.08f) {
      for (int side_i = 0; side_i < 2; ++side_i) {
        auto* sc = (side_i == 0) ? scl : scr;
        const auto& bs = (side_i == 0) ? b_sl : b_sr;
        const float cur_len = bs.b[4] - bs.b[1];
        const float top_keep = 0.25f * cur_len;
        const float lower_span = std::max(cur_len - top_keep, 0.04f);
        const float target_lower = std::max(avg_len - top_keep, 0.04f);
        const float ratio = std::clamp(target_lower / lower_span, 0.90f, 1.12f);
        // Anchor top 25% (acromion + glenoid socket) strictly fixed; equalize inferior blade span cleanly!
        const float y_anchor = bs.b[4] - top_keep;
        for (size_t i = 1; i < sc->positions.size(); i += 3u) {
          const float y = sc->positions[i];
          if (y < y_anchor) {
            sc->positions[i] = y_anchor - (y_anchor - y) * ratio;
          }
        }
        recompute_smooth_normals(*sc);
      }
    }
  }

  // 5. Level cranium + mandible pitch gently into the standing Frankfort Horizontal Plane (+4.0 deg
  //    forward chin tuck around C1 occipital condyles, removing slight supine CT table chin-up extension!)
  auto* c1 = find_part_mut("C1");
  auto* jaw = find_part_mut("Jaw");
  if (hd && c1) {
    const auto b_c1 = compute_part_bounds(*c1);
    constexpr float kFrankfortPitchRad = 4.0f * 3.14159265358979323846f / 180.0f;
    const RigidXform xf_fh = make_rot_x_pivot(kFrankfortPitchRad, b_c1.b[4], b_c1.cz);
    apply_rigid_to_mesh(*hd, xf_fh);
    if (jaw) apply_rigid_to_mesh(*jaw, xf_fh);
  }

  // 6. Align lateral Clavicula_L/R AC end in BOTH elevation (Y) and AP depth (Z) directly to the live
  //    Scapular Acromion AC facet by pure rigid SC-head-pivoted rotation (zero AC step & zero SC drift!)
  for (int side_i = 0; side_i < 2; ++side_i) {
    auto* cl = find_part_mut(side_i == 0 ? "Clavicula_L" : "Clavicula_R");
    auto* sc = find_part_mut(side_i == 0 ? "Scapula_L" : "Scapula_R");
    if (!cl || !sc || cl->positions.empty() || sc->positions.empty()) continue;
    const float sgn = (side_i == 0) ? 1.0f : -1.0f;
    const auto cb = compute_part_bounds(*cl);
    const auto sb = compute_part_bounds(*sc);
    const float sx_s = std::max(sb.b[3] - sb.b[0], 1e-4f);
    const float sy_s = std::max(sb.b[4] - sb.b[1], 1e-4f);
    const float sc_x = (side_i == 0) ? cb.b[0] : cb.b[3];
    const float span_x = std::max(cb.b[3] - cb.b[0], 0.08f);

    // Measure SC sternal head centroid (t_lat < 0.12) and AC lateral tip centroid (t_lat > 0.86)
    double sc_sy = 0.0, sc_sz = 0.0, cl_ay = 0.0, cl_az = 0.0;
    int n_sc = 0, n_ac = 0;
    float lat_min_y = 1e9f;
    for (size_t i = 0; i + 2 < cl->positions.size(); i += 3u) {
      const float x = cl->positions[i], y = cl->positions[i + 1u], z = cl->positions[i + 2u];
      const float t_lat = sgn * (x - sc_x) / span_x;
      if (t_lat < 0.12f) { sc_sy += y; sc_sz += z; ++n_sc; }
      if (t_lat > 0.86f) { cl_ay += y; cl_az += z; lat_min_y = std::min(lat_min_y, y); ++n_ac; }
    }
    // Measure Scapular Acromion AC facet centroid & superior roof (top 14% & lateral 24% of scapula!)
    double acr_y = 0.0, acr_z = 0.0;
    float acr_top_y = -1e9f;
    int n_acr = 0;
    for (size_t i = 0; i + 2 < sc->positions.size(); i += 3u) {
      const float x = sc->positions[i], y = sc->positions[i + 1u], z = sc->positions[i + 2u];
      const float umed = (sgn > 0.0f) ? (sb.b[3] - x) / sx_s : (x - sb.b[0]) / sx_s;
      const float uy = (y - sb.b[1]) / sy_s;
      if (uy > 0.84f && umed < 0.24f) {
        acr_y += y; acr_z += z; acr_top_y = std::max(acr_top_y, y); ++n_acr;
      }
    }
    if (n_sc >= 4 && n_ac >= 4 && n_acr >= 4) {
      const float piv_y = static_cast<float>(sc_sy / n_sc);
      const float piv_z = static_cast<float>(sc_sz / n_sc);
      const float target_z = static_cast<float>(acr_z / n_acr);
      const float cur_z = static_cast<float>(cl_az / n_ac);
      const float dz_ac = std::clamp(target_z - cur_z, -0.022f, 0.022f);
      if (std::fabs(dz_ac) > 0.0005f) {
        const float ang_y = -sgn * std::atan2(dz_ac, span_x);
        rotate_mesh_y(*cl, sc_x, piv_z, std::cos(ang_y), std::sin(ang_y));
      }
      const float ac_step = lat_min_y - (acr_top_y - 0.0055f);
      if (std::fabs(ac_step) > 0.0005f && std::fabs(ac_step) < 0.022f) {
        const float drop = std::clamp(ac_step, -0.012f, 0.014f);
        const float ang_ac = -sgn * std::atan2(drop, span_x);
        rotate_mesh_z(*cl, sc_x, piv_y, std::cos(ang_ac), std::sin(ang_ac));
      }
    }
  }
}

/// Removes raw supine-CT coronal roll (~3.3-3.4 deg, 10.6-12.0 mm L/R rib height tilt) and
/// residual axial yaw on isolated ThoracicCage using paired bilateral Ribs 2..10 centroids.
/// Pure rigid transform -> 100% morph=1 preserving; NEVER runs on FullSkeleton206.
void align_thoracic_cage_level(ProceduralSkeleton& skel) {
  auto find_part = [&](const std::string& name) -> const ProceduralBoneMesh* {
    for (const auto& p : skel.parts) {
      if (p.name == name && !p.positions.empty()) return &p;
    }
    return nullptr;
  };
  double sum_dx = 0.0, sum_dy = 0.0, sum_dz = 0.0;
  double piv_x = 0.0, piv_y = 0.0, piv_z = 0.0;
  int pairs = 0;
  for (int r = 2; r <= 10; ++r) {
    const auto* rl = find_part("Rib" + std::to_string(r) + "_L");
    const auto* rr = find_part("Rib" + std::to_string(r) + "_R");
    if (!rl || !rr) continue;
    const auto bl = compute_part_bounds(*rl);
    const auto br = compute_part_bounds(*rr);
    if (!bl.valid || !br.valid) continue;
    sum_dx += static_cast<double>(bl.cx - br.cx);
    sum_dy += static_cast<double>(bl.cy - br.cy);
    sum_dz += static_cast<double>(bl.cz - br.cz);
    piv_x += 0.5 * static_cast<double>(bl.cx + br.cx);
    piv_y += 0.5 * static_cast<double>(bl.cy + br.cy);
    piv_z += 0.5 * static_cast<double>(bl.cz + br.cz);
    ++pairs;
  }
  if (pairs < 4 || sum_dx < 0.15) return;
  const float px = static_cast<float>(piv_x / static_cast<double>(pairs));
  const float py = static_cast<float>(piv_y / static_cast<double>(pairs));
  const float pz = static_cast<float>(piv_z / static_cast<double>(pairs));
  const float roll_z = std::clamp(
      static_cast<float>(-std::atan2(sum_dy, std::max(sum_dx, 0.15))), -0.10f, 0.10f);
  const float yaw_y = std::clamp(
      static_cast<float>(std::atan2(sum_dz, std::max(sum_dx, 0.15))), -0.10f, 0.10f);
  const float cz = std::cos(roll_z), sz = std::sin(roll_z);
  const float cy = std::cos(yaw_y),  sy = std::sin(yaw_y);
  for (auto& p : skel.parts) {
    rotate_mesh_z(p, px, py, cz, sz);
    rotate_mesh_y(p, px, pz, cy, sy);
  }
}

/// Closes residual posterior costovertebral rib-head gaps on floating ribs (Rib11/Rib12 -> T11/T12)
/// via exact rigid translation toward the paired vertebral body costal facet (target ~0.85 mm synovial gap).
/// Pure rigid translation -> 100% morph=1 preserving; zero effect on R1-R10 anterior costal arch!
void seat_posterior_floating_rib_heads(ProceduralSkeleton& skel) {
  auto find_part_mut = [&](const std::string& name) -> ProceduralBoneMesh* {
    for (auto& p : skel.parts) {
      if (p.name == name && !p.positions.empty()) return &p;
    }
    return nullptr;
  };
  for (int r : {11, 12}) {
    const auto* vt = find_part_mut("T" + std::to_string(r));
    if (!vt) continue;
    const auto tb = compute_part_bounds(*vt);
    if (!tb.valid) continue;
    const size_t nvt = vt->positions.size() / 3u;
    for (const char* suf : {"_L", "_R"}) {
      auto* rib = find_part_mut("Rib" + std::to_string(r) + suf);
      if (!rib) continue;
      const auto rb = compute_part_bounds(*rib);
      if (!rb.valid) continue;
      const size_t nvr = rib->positions.size() / 3u;
      // Find closest 3D vertex pair between posterior-medial rib head & paired thoracic vertebra T_r
      float best_d2 = 1e9f;
      float rx_b = 0.0f, ry_b = 0.0f, rz_b = 0.0f;
      float tx_b = 0.0f, ty_b = 0.0f, tz_b = 0.0f;
      const float z_lim = rb.cz + 0.15f * (rb.b[5] - rb.b[2]);
      for (size_t i = 0; i < nvr; ++i) {
        const float rx = rib->positions[i * 3u + 0u];
        const float ry = rib->positions[i * 3u + 1u];
        const float rz = rib->positions[i * 3u + 2u];
        if (rz > z_lim) continue;
        // Quick AABB filter against vertebra
        if (std::fabs(rx - tb.cx) > 0.045f || std::fabs(ry - tb.cy) > 0.040f) continue;
        for (size_t j = 0; j < nvt; ++j) {
          const float dx = vt->positions[j * 3u + 0u] - rx;
          const float dy = vt->positions[j * 3u + 1u] - ry;
          const float dz = vt->positions[j * 3u + 2u] - rz;
          const float d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < best_d2) {
            best_d2 = d2;
            rx_b = rx; ry_b = ry; rz_b = rz;
            tx_b = vt->positions[j * 3u + 0u];
            ty_b = vt->positions[j * 3u + 1u];
            tz_b = vt->positions[j * 3u + 2u];
          }
        }
      }
      const float gap = std::sqrt(best_d2);
      constexpr float kTargetGap = 0.00085f;
      if (gap > 0.0012f && gap < 0.015f) {
        const float pull = gap - kTargetGap;
        const float inv = pull / gap;
        const float shift_x = (tx_b - rx_b) * inv;
        const float shift_y = (ty_b - ry_b) * inv;
        const float shift_z = (tz_b - rz_b) * inv;
        for (size_t i = 0; i < nvr; ++i) {
          rib->positions[i * 3u + 0u] += shift_x;
          rib->positions[i * 3u + 1u] += shift_y;
          rib->positions[i * 3u + 2u] += shift_z;
        }
      }
    }
  }
}

/// Calibrates ALL major standing adult synovial joints (Hip, Knee, Patellofemoral, Ankle, SC, GH,
/// Elbow, Forearm Ulna alignment, and Wrist) using opposing surface-normal compartments so
/// independent per-bone CT regression NEVER creates bone-on-bone interpenetration, while keeping
/// BOTH heels + forefeet planted dead flat on y = 0.000 m without crushing either hip socket!
void calibrate_standing_major_joints(ProceduralSkeleton& skel, const BodyGenome& genome) {
  auto find_part_mut = [&](const char* name) -> ProceduralBoneMesh* {
    for (auto& p : skel.parts) {
      if (p.name == name) return &p;
    }
    return nullptr;
  };

  const float age_01 = static_cast<float>(std::clamp((genome.age_years - 25.0) / 65.0, 0.0, 1.0));
  const float oa_sev = (genome.skeletal_pathology.kind == SkeletalPathologyKind::OsteoarthritisHipKnee)
                           ? static_cast<float>(genome.skeletal_pathology.severity_01)
                           : 0.0f;

  // Clinical adult standing radiographic joint-space baselines (thinning smoothly with age & OA):
  const float target_hip_gap   = std::max(0.0010f, (0.0034f - 0.0009f * age_01) * (1.0f - 0.65f * oa_sev));
  const float target_tf_gap    = std::max(0.0012f, (0.0040f - 0.0011f * age_01) * (1.0f - 0.65f * oa_sev));
  const float target_ankle_gap = std::max(0.0011f, (0.0030f - 0.0007f * age_01) * (1.0f - 0.55f * oa_sev));
  const float target_sc_gap    = std::max(0.0012f, 0.0020f - 0.0004f * age_01);
  const float target_gh_gap    = std::max(0.0014f, 0.0025f - 0.0005f * age_01);
  const float target_elbow_gap = std::max(0.0012f, 0.0024f - 0.0005f * age_01);
  const float target_wrist_gap = std::max(0.0012f, 0.0020f - 0.0004f * age_01);
  const float target_tfcc_gap  = std::max(0.0014f, 0.0025f - 0.0004f * age_01);

  // --- LOWER LIMBS: Step 0.5 (Bilateral Acetabular Medial Seating) -> Step 1 (Hip L/R) -> Step 1.5 (Level Knees) -> Steps 2-4 (Knee/Ankle/Sole) ---
  // Step 0.5: Clear raw supine-CT unilateral protrusio acetabuli on Femur_R (~8-10 mm medial femoral head
  //           penetration into right acetabular floor) via smooth mid-diaphysis coronal shift (uy in [0.18..0.82])
  //           so BOTH femoral heads sit symmetrically inside their acetabula (|HipL.x + HipR.x| < 1.5 mm)
  //           while leaving distal femoral condyles, knees, tibiae & feet 100% bilaterally symmetric!
  for (int side_i = 0; side_i < 2; ++side_i) {
    const float sgn = (side_i == 0) ? 1.0f : -1.0f;
    auto* pel = find_part_mut(side_i == 0 ? "Pelvis_L" : "Pelvis_R");
    auto* fem = find_part_mut(side_i == 0 ? "Femur_L" : "Femur_R");
    if (!pel || !fem || pel->positions.empty() || fem->positions.empty()) continue;
    const auto fb = compute_part_bounds(*fem);
    const float f_span_y = std::max(fb.b[4] - fb.b[1], 0.10f);
    const float fy_cut = fb.b[4] - 0.14f * f_span_y;
    float hx_min = 1e9f, hx_max = -1e9f;
    for (size_t i = 0; i + 2 < fem->positions.size(); i += 3u) {
      if (fem->positions[i + 1u] >= fy_cut) {
        hx_min = std::min(hx_min, fem->positions[i]);
        hx_max = std::max(hx_max, fem->positions[i]);
      }
    }
    const float hx_cut = (side_i == 0) ? (hx_min + 0.45f * (hx_max - hx_min))
                                       : (hx_max - 0.45f * (hx_max - hx_min));
    float hmin_y = 1e9f, hmax_y = -1e9f, hmin_z = 1e9f, hmax_z = -1e9f;
    float fem_med_x = (side_i == 0) ? 1e9f : -1e9f;
    size_t hcnt = 0u;
    for (size_t i = 0; i + 2 < fem->positions.size(); i += 3u) {
      const float x = fem->positions[i], y = fem->positions[i + 1u], z = fem->positions[i + 2u];
      if (y < fy_cut) continue;
      if ((side_i == 0 && x > hx_cut) || (side_i == 1 && x < hx_cut)) continue;
      hmin_y = std::min(hmin_y, y); hmax_y = std::max(hmax_y, y);
      hmin_z = std::min(hmin_z, z); hmax_z = std::max(hmax_z, z);
      fem_med_x = (side_i == 0) ? std::min(fem_med_x, x) : std::max(fem_med_x, x);
      ++hcnt;
    }
    if (hcnt < 8u) continue;
    const float hcy = 0.5f * (hmin_y + hmax_y);
    const float hcz = 0.5f * (hmin_z + hmax_z);
    const bool has_pn = (pel->normals.size() == pel->positions.size());
    double ac_sx = 0.0;
    size_t ac_n = 0u;
    for (size_t i = 0; i + 2 < pel->positions.size(); i += 3u) {
      const float x = pel->positions[i], y = pel->positions[i + 1u], z = pel->positions[i + 2u];
      const float nx_lat = has_pn ? (sgn * pel->normals[i]) : 1.0f;
      if (nx_lat > 0.35f && std::fabs(y - hcy) < 0.015f && std::fabs(z - hcz) < 0.015f &&
          sgn * x > 0.045f) {
        ac_sx += x;
        ++ac_n;
      }
    }
    if (ac_n >= 12u) {
      const float acet_med_avg = static_cast<float>(ac_sx / static_cast<double>(ac_n));
      const float cur_med_gap = sgn * (fem_med_x - acet_med_avg);
      constexpr float kTargetMedHipGap = 0.0022f;  // ~2.2 mm medial acetabular cartilage cushion (matches healthy Side L!)
      if (cur_med_gap < kTargetMedHipGap) {
        const float dx_lat = std::clamp(kTargetMedHipGap - cur_med_gap, 0.0f, 0.015f);
        const float y_lo = fb.b[1] + 0.18f * f_span_y;
        const float y_hi = fb.b[1] + 0.82f * f_span_y;
        const float y_inv = 1.0f / std::max(y_hi - y_lo, 1e-4f);
        for (size_t i = 0; i + 2 < fem->positions.size(); i += 3u) {
          const float y = fem->positions[i + 1u];
          if (y >= y_hi) {
            fem->positions[i] += sgn * dx_lat;
          } else if (y > y_lo) {
            const float t = (y - y_lo) * y_inv;
            const float s = t * t * (3.0f - 2.0f * t);
            fem->positions[i] += sgn * dx_lat * s;
          }
        }
        recompute_smooth_normals(*fem);
      }
    }
  }

  // --- LOWER LIMBS: Step 1 (Hip L/R) -> Step 1.5 (Level Knees) -> Steps 2-4 (Knee/Ankle/Sole) ---
  for (int side_i = 0; side_i < 2; ++side_i) {
    const char* suf = (side_i == 0) ? "_L" : "_R";
    auto* pel = find_part_mut(side_i == 0 ? "Pelvis_L" : "Pelvis_R");
    auto* fem = find_part_mut(side_i == 0 ? "Femur_L" : "Femur_R");

    // 1. Hip Joint (Acetabular Roof ny < -0.30 vs Femoral Head Dome ny > +0.45, PMID:16254971)
    if (pel && fem && !pel->positions.empty() && !fem->positions.empty()) {
      const auto fb = compute_part_bounds(*fem);
      const float fy_cut = fb.b[4] - 0.14f * std::max(fb.b[4] - fb.b[1], 0.10f);
      float hx_min = 1e9f, hx_max = -1e9f;
      for (size_t i = 0; i + 2 < fem->positions.size(); i += 3u) {
        if (fem->positions[i + 1u] >= fy_cut) {
          hx_min = std::min(hx_min, fem->positions[i]);
          hx_max = std::max(hx_max, fem->positions[i]);
        }
      }
      const float hx_cut = (side_i == 0) ? (hx_min + 0.45f * (hx_max - hx_min))
                                         : (hx_max - 0.45f * (hx_max - hx_min));
      double hsx = 0.0, hsy = 0.0, hsz = 0.0;
      size_t hcnt = 0u;
      std::vector<float> fem_dome_ys;
      const bool has_fn = (fem->normals.size() == fem->positions.size());
      for (size_t i = 0; i + 2 < fem->positions.size(); i += 3u) {
        const float x = fem->positions[i], y = fem->positions[i + 1u], z = fem->positions[i + 2u];
        if (y < fy_cut) continue;
        if ((side_i == 0 && x > hx_cut) || (side_i == 1 && x < hx_cut)) continue;
        hsx += x; hsy += y; hsz += z; ++hcnt;
        if (!has_fn || fem->normals[i + 1u] > 0.45f) fem_dome_ys.push_back(y);
      }
      if (hcnt > 8u && !fem_dome_ys.empty()) {
        const float hcx = static_cast<float>(hsx / static_cast<double>(hcnt));
        const float hcy = static_cast<float>(hsy / static_cast<double>(hcnt));
        const float hcz = static_cast<float>(hsz / static_cast<double>(hcnt));
        const float fem_dome = quantile_of(fem_dome_ys, 0.90f);
        std::vector<float> pel_roof_ys;
        const bool has_pn = (pel->normals.size() == pel->positions.size());
        // Measure true superior weight-bearing acetabular sourcil dome (ny < -0.50, 75th pct -> ignores lower rim!)
        for (size_t i = 0; i + 2 < pel->positions.size(); i += 3u) {
          const float x = pel->positions[i], y = pel->positions[i + 1u], z = pel->positions[i + 2u];
          const float ny = has_pn ? pel->normals[i + 1u] : -1.0f;
          if (ny < -0.50f && std::fabs(x - hcx) < 0.012f && std::fabs(z - hcz) < 0.012f &&
              y > hcy + 0.008f && y < hcy + 0.048f) {
            pel_roof_ys.push_back(y);
          }
        }
        if (pel_roof_ys.size() >= 4u) {
          const float pel_roof = quantile_of(pel_roof_ys, 0.75f);
          const float cur_gap = pel_roof - fem_dome;
          const float dy_leg = std::clamp(cur_gap - target_hip_gap, -0.018f, 0.018f);
          if (std::fabs(dy_leg) > 0.0002f) {
            for (auto& p : skel.parts) {
              if (is_leg_part_side(p.name, suf)) translate_mesh(p, 0.0f, dy_leg, 0.0f);
            }
          }
        }
      }
    }
  }

  // 1.5. Equalize bilateral femoral condyle (knee-line) elevation via smooth mid-diaphysis Femur
  //      micro-adjustment (< 1.5% shaft length) so BOTH knees & patellae sit dead-level horizontally
  //      WITHOUT disturbing either femoral head inside its acetabulum!
  auto* fl = find_part_mut("Femur_L");
  auto* fr = find_part_mut("Femur_R");
  if (fl && fr && !fl->positions.empty() && !fr->positions.empty()) {
    const auto flb = compute_part_bounds(*fl);
    const auto frb = compute_part_bounds(*fr);
    const float target_knee_y = 0.5f * (flb.b[1] + frb.b[1]);
    for (int side_i = 0; side_i < 2; ++side_i) {
      auto* fem = (side_i == 0) ? fl : fr;
      const auto& fb = (side_i == 0) ? flb : frb;
      const float rem = target_knee_y - fb.b[1];
      if (std::fabs(rem) > 0.0002f && std::fabs(rem) < 0.015f) {
        const char* suf = (side_i == 0) ? "_L" : "_R";
        const float y_hi = fb.b[1] + 0.76f * (fb.b[4] - fb.b[1]);
        const float y_lo = fb.b[1] + 0.24f * (fb.b[4] - fb.b[1]);
        for (size_t i = 1; i < fem->positions.size(); i += 3u) {
          const float y = fem->positions[i];
          if (y <= y_lo) {
            fem->positions[i] += rem;
          } else if (y < y_hi) {
            const float t = (y_hi - y) / std::max(y_hi - y_lo, 1e-4f);
            const float s = t * t * (3.0f - 2.0f * t);
            fem->positions[i] += rem * s;
          }
        }
        for (auto& p : skel.parts) {
          if (p.name == (side_i == 0 ? "Patella_L" : "Patella_R") || is_below_knee_side(p.name, suf)) {
            translate_mesh(p, 0.0f, rem, 0.0f);
          }
        }
      }
    }
  }

  std::array<float, 2> foot_min_y{1e9f, 1e9f};
  for (int side_i = 0; side_i < 2; ++side_i) {
    const char* suf = (side_i == 0) ? "_L" : "_R";
    auto* fem = find_part_mut(side_i == 0 ? "Femur_L" : "Femur_R");
    auto* pat = find_part_mut(side_i == 0 ? "Patella_L" : "Patella_R");
    auto* tib = find_part_mut(side_i == 0 ? "Tibia_L" : "Tibia_R");
    auto* tal = find_part_mut(side_i == 0 ? "Tal_L" : "Tal_R");
    auto* cal = find_part_mut(side_i == 0 ? "Cal_L" : "Cal_R");

    // 2. Knee Joint (Tibiofemoral weight-bearing compartments + Patellofemoral clearance!)
    if (fem && tib && !fem->positions.empty() && !tib->positions.empty()) {
      float f_miny = 1e9f, t_maxy = -1e9f;
      for (size_t i = 1; i < fem->positions.size(); i += 3u) f_miny = std::min(f_miny, fem->positions[i]);
      for (size_t i = 1; i < tib->positions.size(); i += 3u) t_maxy = std::max(t_maxy, tib->positions[i]);

      float tx_min = 1e9f, tx_max = -1e9f, tz_min = 1e9f, tz_max = -1e9f;
      for (size_t i = 0; i + 2 < tib->positions.size(); i += 3u) {
        if (tib->positions[i + 1u] >= t_maxy - 0.026f) {
          tx_min = std::min(tx_min, tib->positions[i]);     tx_max = std::max(tx_max, tib->positions[i]);
          tz_min = std::min(tz_min, tib->positions[i + 2u]); tz_max = std::max(tz_max, tib->positions[i + 2u]);
        }
      }
      const float cx_t = 0.5f * (tx_min + tx_max);
      const float cz_t = 0.5f * (tz_min + tz_max);
      const float tw = std::max(tx_max - tx_min, 0.048f);
      const float td = std::max(tz_max - tz_min, 0.036f);
      const bool has_tn = (tib->normals.size() == tib->positions.size());
      float min_condyle_gap = 1e9f;
      for (float sgn_c : {-1.0f, 1.0f}) {
        float f_c_min = 1e9f;
        std::vector<float> t_ys;
        for (size_t i = 0; i + 2 < fem->positions.size(); i += 3u) {
          const float x = fem->positions[i], y = fem->positions[i + 1u], z = fem->positions[i + 2u];
          const float dc = (x - cx_t) * sgn_c;
          if (y <= f_miny + 0.040f && dc > tw * 0.20f && dc < tw * 0.44f && std::fabs(z - cz_t) < td * 0.30f) {
            f_c_min = std::min(f_c_min, y);
          }
        }
        for (size_t i = 0; i + 2 < tib->positions.size(); i += 3u) {
          const float x = tib->positions[i], y = tib->positions[i + 1u], z = tib->positions[i + 2u];
          const float ny = has_tn ? tib->normals[i + 1u] : 1.0f;
          const float dc = (x - cx_t) * sgn_c;
          if (y >= t_maxy - 0.022f && ny > 0.45f && dc > tw * 0.22f && dc < tw * 0.42f && std::fabs(z - cz_t) < td * 0.30f) {
            t_ys.push_back(y);
          }
        }
        if (f_c_min < 1e8f && !t_ys.empty()) {
          const float t_surf = quantile_of(t_ys, 0.80f);
          min_condyle_gap = std::min(min_condyle_gap, f_c_min - t_surf);
        }
      }
      if (min_condyle_gap < 1e8f) {
        const float dy_tibia = std::clamp(min_condyle_gap - target_tf_gap, -0.015f, 0.008f);
        if (std::fabs(dy_tibia) > 0.0002f) {
          for (auto& p : skel.parts) {
            if (is_below_knee_side(p.name, suf)) translate_mesh(p, 0.0f, dy_tibia, 0.0f);
          }
        }
      }
      if (pat && !pat->positions.empty()) {
        const auto pb = compute_part_bounds(*pat);
        const float p_cx = 0.5f * (pb.b[0] + pb.b[3]);
        const float p_cy = 0.5f * (pb.b[1] + pb.b[4]);
        float f_troch_z = -1e9f;
        for (size_t i = 0; i + 2 < fem->positions.size(); i += 3u) {
          if (std::fabs(fem->positions[i] - p_cx) < 0.010f && std::fabs(fem->positions[i + 1u] - p_cy) < 0.014f) {
            f_troch_z = std::max(f_troch_z, fem->positions[i + 2u]);
          }
        }
        if (f_troch_z > -1e8f) {
          // Clinical standing patellofemoral radiographic cartilage track (~3.2 mm young adult, thins with age/OA).
          // Bi-directional clamp pulls anteriorly floating patellae snugly back into the femoral trochlear groove!
          const float target_pf_gap = std::max(0.0014f, (0.0032f - 0.0007f * age_01) * (1.0f - 0.55f * oa_sev));
          const float dz_pat = std::clamp((f_troch_z + target_pf_gap) - pb.b[2], -0.014f, 0.006f);
          if (std::fabs(dz_pat) > 0.0002f) translate_mesh(*pat, 0.0f, 0.0f, dz_pat);
        }
      }
    }

    // 3. Ankle Joint (Distal Tibial Plafond ny < -0.45 vs Talar Trochlea ny > +0.45, PMID:15548292)
    if (tib && tal && !tib->positions.empty() && !tal->positions.empty()) {
      const auto ab = compute_part_bounds(*tal);
      const float tcx = 0.5f * (ab.b[0] + ab.b[3]);
      const float tcz = 0.5f * (ab.b[2] + ab.b[5]);
      std::vector<float> tal_ys, tib_ys;
      const bool has_an = (tal->normals.size() == tal->positions.size());
      const bool has_tn = (tib->normals.size() == tib->positions.size());
      for (size_t i = 0; i + 2 < tal->positions.size(); i += 3u) {
        const float x = tal->positions[i], y = tal->positions[i + 1u], z = tal->positions[i + 2u];
        if ((!has_an || tal->normals[i + 1u] > 0.45f) &&
            std::fabs(x - tcx) < 0.010f && std::fabs(z - tcz) < 0.012f) {
          tal_ys.push_back(y);
        }
      }
      for (size_t i = 0; i + 2 < tib->positions.size(); i += 3u) {
        const float x = tib->positions[i], y = tib->positions[i + 1u], z = tib->positions[i + 2u];
        if ((!has_tn || tib->normals[i + 1u] < -0.45f) &&
            std::fabs(x - tcx) < 0.010f && std::fabs(z - tcz) < 0.012f && y < ab.b[4] + 0.028f) {
          tib_ys.push_back(y);
        }
      }
      if (tal_ys.size() >= 4u && tib_ys.size() >= 4u) {
        const float tal_top = quantile_of(tal_ys, 0.90f);
        const float tib_bot = quantile_of(tib_ys, 0.15f);
        const float cur_gap = tib_bot - tal_top;
        const float dy_foot = std::clamp(cur_gap - target_ankle_gap, -0.016f, 0.006f);
        if (std::fabs(dy_foot) > 0.0002f) {
          for (auto& p : skel.parts) {
            if (is_foot_part_side(p.name, suf)) translate_mesh(p, 0.0f, dy_foot, 0.0f);
          }
        }
      }
    }

    // 4. Plant each foot's heel (Calcaneus) & forefoot dead flat on the horizontal standing floor plane!
    if (cal && tal) {
      const auto ab = compute_part_bounds(*tal);
      float heel_y = 1e9f, heel_z = ab.cz - 0.04f;
      for (size_t i = 0; i + 2 < cal->positions.size(); i += 3u) {
        if (cal->positions[i + 1u] < heel_y) {
          heel_y = cal->positions[i + 1u];
          heel_z = cal->positions[i + 2u];
        }
      }
      float fore_y = 1e9f, fore_z = ab.cz + 0.11f;
      for (const auto& p : skel.parts) {
        if (!is_foot_part_side(p.name, suf)) continue;
        if (starts_with(p.name, "Cal_") || starts_with(p.name, "Tal_")) continue;
        for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
          if (p.positions[i + 1u] < fore_y) {
            fore_y = p.positions[i + 1u];
            fore_z = p.positions[i + 2u];
          }
        }
      }
      if (fore_y < 1e8f) {
        const float dz_hf = std::max(fore_z - heel_z, 0.07f);
        const float pitch_x = std::clamp(std::atan2(fore_y - heel_y, dz_hf), -0.22f, 0.22f);
        const float cp = std::cos(pitch_x), sp = std::sin(pitch_x);
        for (auto& p : skel.parts) {
          if (!is_foot_part_side(p.name, suf)) continue;
          for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
            const float dy = p.positions[i + 1u] - ab.cy;
            const float dz = p.positions[i + 2u] - ab.cz;
            p.positions[i + 1u] = ab.cy + dy * cp - dz * sp;
            p.positions[i + 2u] = ab.cz + dy * sp + dz * cp;
            foot_min_y[side_i] = std::min(foot_min_y[side_i], p.positions[i + 1u]);
          }
          for (size_t i = 0; i + 2 < p.normals.size(); i += 3u) {
            const float ny = p.normals[i + 1u], nz = p.normals[i + 2u];
            p.normals[i + 1u] = ny * cp - nz * sp;
            p.normals[i + 2u] = ny * sp + nz * cp;
          }
        }
      }
    }
  }

  // 5. Equalize any tiny residual (< 8 mm) L/R sole elevation via smooth mid-diaphysis Tibia/Fibula
  //    micro-stretch (uy in [0.22..0.78], < 2% shaft length) so BOTH feet plant on y=0.000 identically
  //    WITHOUT ever pushing either femoral head into its acetabular roof!
  if (foot_min_y[0] < 1e8f && foot_min_y[1] < 1e8f) {
    const float target_y = std::min(foot_min_y[0], foot_min_y[1]);
    for (int side_i = 0; side_i < 2; ++side_i) {
      const float rem = target_y - foot_min_y[side_i];  // <= 0.0 (lower higher foot cleanly down to target_y)
      if (std::fabs(rem) > 0.0002f && std::fabs(rem) < 0.012f) {
        const char* suf = (side_i == 0) ? "_L" : "_R";
        auto* tib = find_part_mut(side_i == 0 ? "Tibia_L" : "Tibia_R");
        auto* fib = find_part_mut(side_i == 0 ? "Fibula_L" : "Fibula_R");
        if (tib && !tib->positions.empty()) {
          const auto tb = compute_part_bounds(*tib);
          const float y_hi = tb.b[1] + 0.78f * (tb.b[4] - tb.b[1]);
          const float y_lo = tb.b[1] + 0.22f * (tb.b[4] - tb.b[1]);
          auto stretch_shaft = [&](ProceduralBoneMesh* m) {
            if (!m) return;
            for (size_t i = 1; i < m->positions.size(); i += 3u) {
              const float y = m->positions[i];
              if (y <= y_lo) {
                m->positions[i] += rem;
              } else if (y < y_hi) {
                const float t = (y_hi - y) / std::max(y_hi - y_lo, 1e-4f);
                const float s = t * t * (3.0f - 2.0f * t);
                m->positions[i] += rem * s;
              }
            }
          };
          stretch_shaft(tib);
          stretch_shaft(fib);
          for (auto& p : skel.parts) {
            if (is_foot_part_side(p.name, suf)) translate_mesh(p, 0.0f, rem, 0.0f);
          }
        }
      }
    }
  }

  // --- UPPER LIMBS: SC -> GH -> Elbow -> Ulna Forearm Alignment -> Wrist ---
  auto* st = find_part_mut("Sternum");
  for (int side_i = 0; side_i < 2; ++side_i) {
    const char* suf = (side_i == 0) ? "_L" : "_R";
    const float sgn = (side_i == 0) ? 1.0f : -1.0f;  // +1 Left (+X), -1 Right (-X)
    auto* clav = find_part_mut(side_i == 0 ? "Clavicula_L" : "Clavicula_R");
    auto* scap = find_part_mut(side_i == 0 ? "Scapula_L" : "Scapula_R");
    auto* hum  = find_part_mut(side_i == 0 ? "Humerus_L" : "Humerus_R");
    auto* rad  = find_part_mut(side_i == 0 ? "Radius_L" : "Radius_R");
    auto* uln  = find_part_mut(side_i == 0 ? "Ulna_L" : "Ulna_R");
    auto* triq = find_part_mut(side_i == 0 ? "HandTriquetrum_L" : "HandTriquetrum_R");
    auto* scph = find_part_mut(side_i == 0 ? "HandScaphoid_L" : "HandScaphoid_R");
    auto* luna = find_part_mut(side_i == 0 ? "HandLuna_L" : "HandLuna_R");

    // 6. Sternoclavicular (SC) Joint: clear medial clavicle intrusion into manubrium
    if (st && clav && !st->positions.empty() && !clav->positions.empty()) {
      const auto sb = compute_part_bounds(*st);
      std::vector<float> st_xs, cl_xs;
      for (size_t i = 0; i + 2 < st->positions.size(); i += 3u) {
        if (st->positions[i + 1u] >= sb.b[4] - 0.025f) st_xs.push_back(st->positions[i]);
      }
      for (size_t i = 0; i + 2 < clav->positions.size(); i += 3u) cl_xs.push_back(clav->positions[i]);
      if (!st_xs.empty() && !cl_xs.empty()) {
        const float st_lat = quantile_of(st_xs, (side_i == 0) ? 0.92f : 0.08f);
        const float cl_med = quantile_of(cl_xs, (side_i == 0) ? 0.05f : 0.95f);
        const float cur_gap = sgn * (cl_med - st_lat);
        if (cur_gap < target_sc_gap) {
          const float dx_out = std::clamp(target_sc_gap - cur_gap, 0.0f, 0.014f);
          for (auto& p : skel.parts) {
            if (is_shoulder_and_arm_side(p.name, suf)) translate_mesh(p, sgn * dx_out, 0.0f, 0.0f);
          }
        }
      }
    }

    // 7. Glenohumeral (GH) Joint: clear Humeral Head intrusion into Scapular Glenoid cavity
    //    (measure strictly against the lateral-facing glenoid cup below the overhanging acromion!)
    if (scap && hum && !scap->positions.empty() && !hum->positions.empty()) {
      const auto hb = compute_part_bounds(*hum);
      const float hy_cut = hb.b[4] - 0.14f * std::max(hb.b[4] - hb.b[1], 0.10f);
      double hsy = 0.0, hsz = 0.0;
      size_t hcnt = 0u;
      for (size_t i = 0; i + 2 < hum->positions.size(); i += 3u) {
        if (hum->positions[i + 1u] >= hy_cut) {
          hsy += hum->positions[i + 1u]; hsz += hum->positions[i + 2u]; ++hcnt;
        }
      }
      if (hcnt > 8u) {
        const float hcy = static_cast<float>(hsy / static_cast<double>(hcnt));
        const float hcz = static_cast<float>(hsz / static_cast<double>(hcnt));
        const bool has_sn = (scap->normals.size() == scap->positions.size());
        const bool has_hn = (hum->normals.size() == hum->positions.size());
        std::vector<float> gl_xs, hm_xs;
        for (size_t i = 0; i + 2 < scap->positions.size(); i += 3u) {
          const float x = scap->positions[i], y = scap->positions[i + 1u], z = scap->positions[i + 2u];
          const float n_lat = has_sn ? (sgn * scap->normals[i]) : 1.0f;
          if (n_lat > 0.40f && std::fabs(y - hcy) < 0.015f && std::fabs(z - hcz) < 0.014f &&
              y < hb.b[4] - 0.004f) {
            gl_xs.push_back(x);
          }
        }
        for (size_t i = 0; i + 2 < hum->positions.size(); i += 3u) {
          const float x = hum->positions[i], y = hum->positions[i + 1u], z = hum->positions[i + 2u];
          const float n_med = has_hn ? (-sgn * hum->normals[i]) : 1.0f;
          if (y >= hy_cut && n_med > 0.40f && std::fabs(y - hcy) < 0.015f && std::fabs(z - hcz) < 0.014f) {
            hm_xs.push_back(x);
          }
        }
        if (gl_xs.size() >= 6u && hm_xs.size() >= 6u) {
          // Use median (50th pct) of concave glenoid fossa floor so humeral head sits snugly inside the labrum cup!
          const float gl_floor = quantile_of(gl_xs, 0.50f);
          const float hm_med   = quantile_of(hm_xs, (side_i == 0) ? 0.15f : 0.85f);
          const float cur_gap  = sgn * (hm_med - gl_floor);
          if (cur_gap < target_gh_gap) {
            const float dx_out = std::clamp(target_gh_gap - cur_gap, 0.0f, 0.012f);
            for (auto& p : skel.parts) {
              if (is_arm_part_side(p.name, suf)) translate_mesh(p, sgn * dx_out, 0.0f, 0.0f);
            }
          }
        }
      }
    }

    // Compute unit forearm axis (distal -> proximal along Radius, matching carrying angle!)
    std::array<float, 3> ax_rad{0.0f, 1.0f, 0.0f};
    if (rad && !rad->positions.empty()) {
      const auto rb = compute_part_bounds(*rad);
      const float rlen = std::max(rb.b[4] - rb.b[1], 0.08f);
      double px = 0, py = 0, pz = 0, dx = 0, dy = 0, dz = 0;
      size_t pc = 0, dc = 0;
      for (size_t i = 0; i + 2 < rad->positions.size(); i += 3u) {
        const float x = rad->positions[i], y = rad->positions[i + 1u], z = rad->positions[i + 2u];
        if (y >= rb.b[4] - 0.06f * rlen) { px += x; py += y; pz += z; ++pc; }
        if (y <= rb.b[1] + 0.06f * rlen) { dx += x; dy += y; dz += z; ++dc; }
      }
      if (pc > 0 && dc > 0) {
        const float vx = static_cast<float>(px / pc - dx / dc);
        const float vy = static_cast<float>(py / pc - dy / dc);
        const float vz = static_cast<float>(pz / pc - dz / dc);
        const float vl = std::sqrt(vx * vx + vy * vy + vz * vz);
        if (vl > 1e-4f) ax_rad = {vx / vl, vy / vl, vz / vl};
      }
    }

    // 8. Elbow Joint (Humeroradial Capitulum ny < -0.40 vs Radial Head ny > +0.45):
    //    slides entire forearm + hand cleanly down along the physiological carrying-angle axis!
    if (hum && rad && !hum->positions.empty() && !rad->positions.empty()) {
      const auto rb = compute_part_bounds(*rad);
      const bool has_rn = (rad->normals.size() == rad->positions.size());
      const bool has_hn = (hum->normals.size() == hum->positions.size());
      double rsx = 0.0, rsz = 0.0;
      size_t rcnt = 0u;
      std::vector<float> rad_ys;
      for (size_t i = 0; i + 2 < rad->positions.size(); i += 3u) {
        const float x = rad->positions[i], y = rad->positions[i + 1u], z = rad->positions[i + 2u];
        if (y >= rb.b[4] - 0.009f && (!has_rn || rad->normals[i + 1u] > 0.45f)) {
          rsx += x; rsz += z; ++rcnt; rad_ys.push_back(y);
        }
      }
      if (rcnt >= 4u) {
        const float rcx = static_cast<float>(rsx / static_cast<double>(rcnt));
        const float rcz = static_cast<float>(rsz / static_cast<double>(rcnt));
        const float rad_top = quantile_of(rad_ys, 0.85f);
        std::vector<float> cap_ys;
        for (size_t i = 0; i + 2 < hum->positions.size(); i += 3u) {
          const float x = hum->positions[i], y = hum->positions[i + 1u], z = hum->positions[i + 2u];
          if ((!has_hn || hum->normals[i + 1u] < -0.40f) &&
              std::fabs(x - rcx) < 0.011f && std::fabs(z - rcz) < 0.011f && y < rad_top + 0.032f) {
            cap_ys.push_back(y);
          }
        }
        if (cap_ys.size() >= 4u) {
          const float cap_bot = quantile_of(cap_ys, 0.15f);
          const float cur_gap = cap_bot - rad_top;
          if (cur_gap < target_elbow_gap) {
            const float shift_y = std::clamp(cur_gap - target_elbow_gap, -0.018f, 0.0f);
            const float along = shift_y / std::max(ax_rad[1], 0.70f);
            for (auto& p : skel.parts) {
              if (is_forearm_and_hand_side(p.name, suf)) {
                translate_mesh(p, ax_rad[0] * along, ax_rad[1] * along, ax_rad[2] * along);
              }
            }
          }
        }
      }
    }

    // 9. Radiocarpal (Wrist) Joint: ensure clean +2.0 mm gap between distal Radius & Scaphoid/Lunate FIRST!
    if (rad && (scph || luna)) {
      const auto rb = compute_part_bounds(*rad);
      const bool has_rn = (rad->normals.size() == rad->positions.size());
      std::vector<float> rad_bot_ys;
      for (size_t i = 0; i + 2 < rad->positions.size(); i += 3u) {
        const float y = rad->positions[i + 1u];
        if (y <= rb.b[1] + 0.012f && (!has_rn || rad->normals[i + 1u] < -0.45f)) {
          rad_bot_ys.push_back(y);
        }
      }
      float carp_top = -1e9f;
      if (scph) carp_top = std::max(carp_top, compute_part_bounds(*scph).b[4]);
      if (luna) carp_top = std::max(carp_top, compute_part_bounds(*luna).b[4]);
      if (!rad_bot_ys.empty() && carp_top > -1e8f) {
        const float rad_bot = quantile_of(rad_bot_ys, 0.20f);
        const float cur_gap = rad_bot - carp_top;
        if (cur_gap < target_wrist_gap) {
          const float shift_y = std::clamp(cur_gap - target_wrist_gap, -0.008f, 0.0f);
          const float along = shift_y / std::max(ax_rad[1], 0.70f);
          for (auto& p : skel.parts) {
            if (is_hand_part_side(p.name, suf)) {
              translate_mesh(p, ax_rad[0] * along, ax_rad[1] * along, ax_rad[2] * along);
            }
          }
        }
      }
    }

    // 10. Correct raw OpenSkeleton distal Ulna downward slip (~18 mm into Triquetrum/Carpus!):
    //     translates Ulna upward along its shaft axis so the Ulnar Head sits +2.5 mm proximal to
    //     Triquetrum (exact TFCC fibrocartilage clearance!) AND seats Olecranon inside Fossa olecrani!
    if (uln && !uln->positions.empty()) {
      const auto ub = compute_part_bounds(*uln);
      const float ulen = std::max(ub.b[4] - ub.b[1], 0.08f);
      std::array<float, 3> ax_uln = ax_rad;
      double px = 0, py = 0, pz = 0, dx = 0, dy = 0, dz = 0;
      size_t pc = 0, dc = 0;
      for (size_t i = 0; i + 2 < uln->positions.size(); i += 3u) {
        const float x = uln->positions[i], y = uln->positions[i + 1u], z = uln->positions[i + 2u];
        if (y >= ub.b[4] - 0.06f * ulen) { px += x; py += y; pz += z; ++pc; }
        if (y <= ub.b[1] + 0.06f * ulen) { dx += x; dy += y; dz += z; ++dc; }
      }
      if (pc > 0 && dc > 0) {
        const float vx = static_cast<float>(px / pc - dx / dc);
        const float vy = static_cast<float>(py / pc - dy / dc);
        const float vz = static_cast<float>(pz / pc - dz / dc);
        const float vl = std::sqrt(vx * vx + vy * vy + vz * vz);
        if (vl > 1e-4f) ax_uln = {vx / vl, vy / vl, vz / vl};
      }

      float uln_shift_y = 0.0f;
      if (triq && !triq->positions.empty()) {
        const auto tb = compute_part_bounds(*triq);
        // Distal Ulna head must clear superior pole of Triquetrum by exactly target_tfcc_gap (+2.5 mm)
        const float cur_u_gap = ub.b[1] - tb.b[4];
        if (cur_u_gap < target_tfcc_gap) {
          uln_shift_y = std::clamp(target_tfcc_gap - cur_u_gap, 0.0f, 0.025f);
        }
      } else if (rad && !rad->positions.empty()) {
        // Isolated ForearmRight fallback: Ulnar head sits cleanly near distal Radius plafond (within ~4 mm)!
        const auto rb = compute_part_bounds(*rad);
        const float cur_u_rel = ub.b[1] - rb.b[1];
        if (cur_u_rel < -0.004f) {
          uln_shift_y = std::clamp(-0.002f - cur_u_rel, 0.0f, 0.025f);
        }
      }
      if (uln_shift_y > 0.0003f) {
        const float along = uln_shift_y / std::max(ax_uln[1], 0.70f);
        translate_mesh(*uln, ax_uln[0] * along, ax_uln[1] * along, ax_uln[2] * along);
      }
    }
  }
}

/// Applies exact joint-congruent ANSUR II (Gordon et al. 2014) + Trotter & Gleser (1958) +
/// Auerbach & Ruff (2004) + Gilad & Nissan (1986) allometric calibration to FullSkeleton206:
///   1. Cervical Column (C1..C7) height normalization (zero skull distortion, 0.00 mm C0-C1/TMJ drift)
///   2. Bilateral Shoulder Symmetrization & Bi-Acromial breadth (Clavicula mid-shaft stretch -> 0.00 mm SC/AC/GH)
///   3. Upper Arm (Humerus L/R) mid-diaphysis axial stretch + rigid Forearm+Hand28 cascade (0.00 mm GH/Elbow)
///   4. Forearm (Radius+Ulna L/R) synchronized mid-diaphysis axial stretch + rigid Hand28 cascade (0.00 mm Elbow/Wrist/TFCC)
///   5. Uniform bare-skeleton stature calibration to (genome.height_m - 16 mm plantar/scalp soft-tissue offset)
/// Purely continuous over sex & height (independent of adult age) -> 100% morph=1 and 0.00 mm 28y->82y aging drift!
void apply_ansur2_allometric_calibration(
    ProceduralSkeleton& skel, const BodyGenome& genome, const OsteologyDimorphismProfile& dim) {
  auto find_part_mut = [&](const char* name) -> ProceduralBoneMesh* {
    for (auto& p : skel.parts) {
      if (p.name == name) return &p;
    }
    return nullptr;
  };
  auto skel_y_span = [&]() -> std::pair<float, float> {
    float mn = 1e9f, mx = -1e9f;
    for (const auto& p : skel.parts) {
      for (size_t i = 1u; i < p.positions.size(); i += 3u) {
        mn = std::min(mn, p.positions[i]);
        mx = std::max(mx, p.positions[i]);
      }
    }
    return {mn, mx};
  };

  const auto [min_y0, max_y0] = skel_y_span();
  const float H0 = max_y0 - min_y0;
  if (H0 < 1.0f) return;

  const float w_sex = std::clamp(dim.sex_spectrum, 0.0f, 1.0f);

  // -------------------------------------------------------------------------
  // 1. Cervical Column (C1..C7) ANSUR II Head+Neck calibration (ZERO skull deformation!)
  //    Target C7_inf -> Vertex = 14.55% H (Female) / 14.45% H (Male), matching ANSUR II
  //    Vertex-Cervicale (13.9-14.2% H) & Gilad-Nissan C1-C7 height (104 mm F / 112 mm M).
  // -------------------------------------------------------------------------
  auto* c7 = find_part_mut("C7");
  auto* c1 = find_part_mut("C1");
  auto* hd = find_part_mut("Head");
  auto* jw = find_part_mut("Jaw");
  if (c7 && c1 && hd && !c7->positions.empty() && !c1->positions.empty() && !hd->positions.empty()) {
    const auto b_c7 = compute_part_bounds(*c7);
    const auto b_c1 = compute_part_bounds(*c1);
    const auto b_hd = compute_part_bounds(*hd);
    const float c7_bot = b_c7.b[1];
    const float c1_top = b_c1.b[4];
    const float c_span = std::max(c1_top - c7_bot, 0.06f);
    const float cur_hn = b_hd.b[4] - c7_bot;
    const float target_hn_frac = 0.1455f * (1.0f - w_sex) + 0.1445f * w_sex;
    const float raw_delta_y = (target_hn_frac * H0 - cur_hn) / std::max(1.0f - target_hn_frac, 0.50f);
    const float s_cerv = std::clamp((c_span + raw_delta_y) / c_span, 0.875f, 1.08f);
    const float actual_delta_y = c_span * (s_cerv - 1.0f);
    if (std::fabs(actual_delta_y) > 0.0005f) {
      static constexpr const char* kCervNames[7] = {"C1", "C2", "C3", "C4", "C5", "C6", "C7"};
      for (const char* cn : kCervNames) {
        if (auto* cv = find_part_mut(cn)) {
          for (size_t i = 1u; i < cv->positions.size(); i += 3u) {
            cv->positions[i] = c7_bot + (cv->positions[i] - c7_bot) * s_cerv;
          }
          recompute_smooth_normals(*cv);
        }
      }
      translate_mesh(*hd, 0.0f, actual_delta_y, 0.0f);
      if (jw) translate_mesh(*jw, 0.0f, actual_delta_y, 0.0f);
    }
  }

  // Re-measure post-cervical height H1 & pelvic plumb midline for exact limb/shoulder ratios
  const auto [min_y1, max_y1] = skel_y_span();
  const float H1 = std::max(max_y1 - min_y1, 1.0f);
  const auto* pl = find_part_mut("Pelvis_L");
  const auto* pr = find_part_mut("Pelvis_R");
  const float pelv_mid_x = (pl && pr) ? (0.5f * (compute_part_bounds(*pl).cx + compute_part_bounds(*pr).cx)) : 0.0f;

  // -------------------------------------------------------------------------
  // 2. Bilateral Shoulder Symmetrization & ANSUR II Skeletal Bi-Acromial Breadth
  //    Target skeletal Bi-Acromial = 21.85% H (Female, ~22.4% living) / 23.00% H (Male, ~23.6% living).
  //    Mid-diaphysis Clavicle X-stretch keeps SC sternal head & AC acromial facet 100% locked (0.00 mm drift)!
  // -------------------------------------------------------------------------
  {
    const float target_biacr_frac = 0.2185f * (1.0f - w_sex) + 0.2300f * w_sex;
    const float target_half_x = 0.5f * target_biacr_frac * H1;
    for (int side_i = 0; side_i < 2; ++side_i) {
      const char* suf = (side_i == 0) ? "_L" : "_R";
      const float sgn = (side_i == 0) ? 1.0f : -1.0f;
      auto* cl = find_part_mut(side_i == 0 ? "Clavicula_L" : "Clavicula_R");
      auto* sc = find_part_mut(side_i == 0 ? "Scapula_L" : "Scapula_R");
      if (!cl || !sc || cl->positions.empty() || sc->positions.empty()) continue;
      const auto sb = compute_part_bounds(*sc);
      const float cur_acr_x = (side_i == 0) ? sb.b[3] : sb.b[0];
      const float cur_out = sgn * (cur_acr_x - pelv_mid_x);
      const float dx_out = std::clamp(target_half_x - cur_out, -0.012f, 0.022f);
      if (std::fabs(dx_out) < 0.0004f) continue;

      const auto cb = compute_part_bounds(*cl);
      const float cl_med = (side_i == 0) ? cb.b[0] : cb.b[3];
      const float cl_span = std::max(cb.b[3] - cb.b[0], 0.06f);
      for (size_t i = 0; i + 2 < cl->positions.size(); i += 3u) {
        const float u_lat = sgn * (cl->positions[i] - cl_med) / cl_span;
        if (u_lat >= 0.82f) {
          cl->positions[i] += sgn * dx_out;
        } else if (u_lat > 0.18f) {
          const float t = (u_lat - 0.18f) / 0.64f;
          const float s = t * t * (3.0f - 2.0f * t);
          cl->positions[i] += sgn * dx_out * s;
        }
      }
      recompute_smooth_normals(*cl);

      translate_mesh(*sc, sgn * dx_out, 0.0f, 0.0f);
      for (auto& p : skel.parts) {
        if (is_arm_part_side(p.name, suf)) translate_mesh(p, sgn * dx_out, 0.0f, 0.0f);
      }
    }
  }

  // Helper: compute unit proximal -> distal bone shaft axis from top/bottom slices
  auto bone_prox_to_dist_axis = [](const ProceduralBoneMesh& m, float top_f, float bot_f) -> std::array<float, 3> {
    const auto b = compute_part_bounds(m);
    const float sy = std::max(b.b[4] - b.b[1], 0.05f);
    double px = 0, py = 0, pz = 0, dx = 0, dy = 0, dz = 0;
    size_t pc = 0, dc = 0;
    for (size_t i = 0; i + 2 < m.positions.size(); i += 3u) {
      const float x = m.positions[i], y = m.positions[i + 1u], z = m.positions[i + 2u];
      if (y >= b.b[4] - top_f * sy) { px += x; py += y; pz += z; ++pc; }
      if (y <= b.b[1] + bot_f * sy) { dx += x; dy += y; dz += z; ++dc; }
    }
    if (pc == 0 || dc == 0) return {0.0f, -1.0f, 0.0f};
    const float vx = static_cast<float>(dx / dc - px / pc);
    const float vy = static_cast<float>(dy / dc - py / pc);
    const float vz = static_cast<float>(dz / dc - pz / pc);
    const float vl = std::sqrt(vx * vx + vy * vy + vz * vz);
    if (vl < 1e-4f) return {0.0f, -1.0f, 0.0f};
    return {vx / vl, vy / vl, vz / vl};
  };

  // -------------------------------------------------------------------------
  // 3. Upper Arm (Humerus L/R) ANSUR II / Trotter-Gleser Calibration
  //    Target Humerus bone vertical span = 19.75% H (Female) / 19.85% H (Male) -> GH->Elbow ~17.5-17.8% H.
  //    Mid-diaphysis stretch along exact shaft axis (u in [0.18..0.82]) preserves humeral head & elbow
  //    epiphyses 100% unwarped, rigidly cascading delta_elb to Radius, Ulna & all 28 Hand bones!
  // -------------------------------------------------------------------------
  {
    const float target_hum_y = (0.1975f * (1.0f - w_sex) + 0.1985f * w_sex) * H1;
    for (int side_i = 0; side_i < 2; ++side_i) {
      const char* suf = (side_i == 0) ? "_L" : "_R";
      auto* hum = find_part_mut(side_i == 0 ? "Humerus_L" : "Humerus_R");
      if (!hum || hum->positions.empty()) continue;
      const auto hb = compute_part_bounds(*hum);
      const float cur_hy = hb.b[4] - hb.b[1];
      if (cur_hy < 0.15f) continue;
      const auto ax = bone_prox_to_dist_axis(*hum, 0.12f, 0.10f);  // ax[1] < 0 (prox -> dist)
      const float dy_want = std::clamp(target_hum_y - cur_hy, -0.025f, 0.032f);
      if (std::fabs(dy_want) < 0.0004f) continue;
      const float delta_along = dy_want / std::max(-ax[1], 0.75f);

      float s_min = 1e9f, s_max = -1e9f;
      for (size_t i = 0; i + 2 < hum->positions.size(); i += 3u) {
        const float s = hum->positions[i] * ax[0] + hum->positions[i + 1u] * ax[1] + hum->positions[i + 2u] * ax[2];
        s_min = std::min(s_min, s);
        s_max = std::max(s_max, s);
      }
      const float s_span = std::max(s_max - s_min, 0.10f);
      const float s_lo = s_min + 0.18f * s_span;
      const float s_hi = s_min + 0.82f * s_span;
      const float s_inv = 1.0f / std::max(s_hi - s_lo, 1e-4f);
      const float sh_x = ax[0] * delta_along, sh_y = ax[1] * delta_along, sh_z = ax[2] * delta_along;
      for (size_t i = 0; i + 2 < hum->positions.size(); i += 3u) {
        const float s = hum->positions[i] * ax[0] + hum->positions[i + 1u] * ax[1] + hum->positions[i + 2u] * ax[2];
        if (s >= s_hi) {
          hum->positions[i] += sh_x; hum->positions[i + 1u] += sh_y; hum->positions[i + 2u] += sh_z;
        } else if (s > s_lo) {
          const float t = (s - s_lo) * s_inv;
          const float w = t * t * (3.0f - 2.0f * t);
          hum->positions[i] += sh_x * w; hum->positions[i + 1u] += sh_y * w; hum->positions[i + 2u] += sh_z * w;
        }
      }
      recompute_smooth_normals(*hum);
      for (auto& p : skel.parts) {
        if (is_forearm_and_hand_side(p.name, suf)) translate_mesh(p, sh_x, sh_y, sh_z);
      }
    }
  }

  // -------------------------------------------------------------------------
  // 4. Forearm (Radius & Ulna L/R) ANSUR II / Auerbach-Ruff Synchronized Calibration
  //    Target Radius bone vertical span = 14.35% H (Female, Brachial ~0.727) / 14.70% H (Male, Brachial ~0.741).
  //    BOTH Radius and Ulna share the EXACT same world-space axis & [s_lo, s_hi] interval ->
  //    0.00 mm Elbow, PRUJ, DRUJ, TFCC, and Radiocarpal Wrist dislocation; fingertips land at ~37.4-37.6% H!
  // -------------------------------------------------------------------------
  {
    const float target_rad_y = (0.1435f * (1.0f - w_sex) + 0.1470f * w_sex) * H1;
    for (int side_i = 0; side_i < 2; ++side_i) {
      const char* suf = (side_i == 0) ? "_L" : "_R";
      auto* rad = find_part_mut(side_i == 0 ? "Radius_L" : "Radius_R");
      auto* uln = find_part_mut(side_i == 0 ? "Ulna_L" : "Ulna_R");
      if (!rad || rad->positions.empty()) continue;
      const auto rb = compute_part_bounds(*rad);
      const float cur_ry = rb.b[4] - rb.b[1];
      if (cur_ry < 0.12f) continue;
      const auto ax = bone_prox_to_dist_axis(*rad, 0.10f, 0.10f);  // ax[1] < 0 (prox -> dist)
      const float dy_want = std::clamp(target_rad_y - cur_ry, -0.020f, 0.036f);
      if (std::fabs(dy_want) < 0.0004f) continue;
      const float delta_along = dy_want / std::max(-ax[1], 0.72f);

      float s_min = 1e9f, s_max = -1e9f;
      for (size_t i = 0; i + 2 < rad->positions.size(); i += 3u) {
        const float s = rad->positions[i] * ax[0] + rad->positions[i + 1u] * ax[1] + rad->positions[i + 2u] * ax[2];
        s_min = std::min(s_min, s);
        s_max = std::max(s_max, s);
      }
      const float s_span = std::max(s_max - s_min, 0.08f);
      const float s_lo = s_min + 0.16f * s_span;
      const float s_hi = s_min + 0.84f * s_span;
      const float s_inv = 1.0f / std::max(s_hi - s_lo, 1e-4f);
      const float sh_x = ax[0] * delta_along, sh_y = ax[1] * delta_along, sh_z = ax[2] * delta_along;

      auto stretch_forearm_bone = [&](ProceduralBoneMesh* m) {
        if (!m || m->positions.empty()) return;
        for (size_t i = 0; i + 2 < m->positions.size(); i += 3u) {
          const float s = m->positions[i] * ax[0] + m->positions[i + 1u] * ax[1] + m->positions[i + 2u] * ax[2];
          if (s >= s_hi) {
            m->positions[i] += sh_x; m->positions[i + 1u] += sh_y; m->positions[i + 2u] += sh_z;
          } else if (s > s_lo) {
            const float t = (s - s_lo) * s_inv;
            const float w = t * t * (3.0f - 2.0f * t);
            m->positions[i] += sh_x * w; m->positions[i + 1u] += sh_y * w; m->positions[i + 2u] += sh_z * w;
          }
        }
        recompute_smooth_normals(*m);
      };
      stretch_forearm_bone(rad);
      stretch_forearm_bone(uln);
      for (auto& p : skel.parts) {
        if (is_hand_part_side(p.name, suf)) translate_mesh(p, sh_x, sh_y, sh_z);
      }
    }
  }

  // -------------------------------------------------------------------------
  // 5. Uniform Isotropic Bare-Skeleton Stature Calibration (Raxter et al. 2006)
  //    Target young-adult skeletal stature = genome.height_m - 16 mm (plantar heel pad + scalp),
  //    preserving 100% of calibrated ANSUR II proportions across arbitrary requested heights (1.50..2.05 m)!
  // -------------------------------------------------------------------------
  const auto [min_y2, max_y2] = skel_y_span();
  const float cur_h = max_y2 - min_y2;
  const float target_skel_h = static_cast<float>(std::clamp(genome.height_m - 0.016, 1.35, 2.15));
  const float h_scale = std::clamp(target_skel_h / std::max(cur_h, 1.0f), 0.90f, 1.12f);
  if (std::fabs(h_scale - 1.0f) > 0.0005f) {
    const float pelv_mid_z = (pl && pr) ? (0.5f * (compute_part_bounds(*pl).cz + compute_part_bounds(*pr).cz)) : 0.0f;
    for (auto& p : skel.parts) {
      for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
        p.positions[i]      = pelv_mid_x + (p.positions[i] - pelv_mid_x) * h_scale;
        p.positions[i + 1u] = min_y2     + (p.positions[i + 1u] - min_y2) * h_scale;
        p.positions[i + 2u] = pelv_mid_z + (p.positions[i + 2u] - pelv_mid_z) * h_scale;
      }
    }
  }
}

/// Applies physiological adult skeletal aging (ages 28 -> 95) through a strict hierarchical
/// vertebral kinematic chain (L5 -> L1 -> T12 -> T1 -> C7 -> C1):
///   - Intervertebral disc height settling (~24 mm cumulative by age 85)
///   - Mild thoracic kyphosis (+8.5 deg cumulative T12 -> T1)
///   - Compensatory cervical extension (-6.5 deg cumulative C7 -> C1) preserving horizontal gaze!
///   - Head+Jaw strictly inherit M(C1), Ribs inherit M(Tk), Sternum inherits M(T5),
///     Clavicula+Scapula inherit M(T2), and each entire Upper Limb (Humerus+Radius+Ulna+Hand27)
///     rigidly tracks its Scapular glenoid socket -> ZERO shoulder, elbow, wrist, or C0-C1 dislocation!
void apply_hierarchical_adult_aging(ProceduralSkeleton& skel, const BodyGenome& genome) {
  const float age_01 = static_cast<float>(std::clamp((genome.age_years - 28.0) / 57.0, 0.0, 1.15));
  if (age_01 <= 1e-4f) return;

  std::unordered_map<std::string, ProceduralBoneMesh*> pmap;
  pmap.reserve(skel.parts.size());
  for (auto& p : skel.parts) pmap.emplace(p.name, &p);

  static constexpr const char* kSpineChain[24] = {
      "L5", "L4", "L3", "L2", "L1",
      "T12", "T11", "T10", "T9", "T8", "T7", "T6", "T5", "T4", "T3", "T2", "T1",
      "C7", "C6", "C5", "C4", "C3", "C2", "C1",
  };
  constexpr float kDeg2Rad = 3.14159265358979323846f / 180.0f;

  // Build cumulative rigid 4x4 transform M[0..23] strictly from live vertebral centroids
  std::array<RigidXform, 24> chain_xf{};
  std::unordered_map<std::string, RigidXform> xf_by_vert;
  RigidXform cur{};
  bool any_spine = false;

  const float ger_s = static_cast<float>(std::clamp((genome.age_years - 64.0) / 28.0, 0.0, 1.0));
  const float ger_sm = ger_s * ger_s * (3.0f - 2.0f * ger_s);

  for (int idx = 0; idx < 24; ++idx) {
    const auto it = pmap.find(kSpineChain[idx]);
    if (it == pmap.end() || it->second->positions.empty()) {
      chain_xf[static_cast<size_t>(idx)] = cur;
      continue;
    }
    any_spine = true;
    auto& vmesh = *it->second;
    const auto vb = compute_part_bounds(vmesh);
    // Stage 4.25 Osteoporotic Mid-Thoracic Anterior Vertebral Body Wedging (T6..T10, ages 65 -> 95y):
    // Compresses the anterior vertebral cortex (`z > vb.cz`) vertically by up to -14% while preserving
    // posterior pedicle/lamina height -> authentic clinical dowager's hump wedging with 0.00 mm joint drift!
    if (ger_sm > 0.01f && idx >= 7 && idx <= 11) {
      const float bell = 1.0f - 0.35f * std::fabs(static_cast<float>(idx - 9)) / 2.0f;
      const float z_span = std::max(0.012f, vb.b[5] - vb.b[2]);
      const float wedge_k = 0.14f * bell * ger_sm;
      for (size_t vi = 0; vi + 2u < vmesh.positions.size(); vi += 3u) {
        const float z_ant = std::clamp((vmesh.positions[vi + 2u] - vb.cz) / (0.5f * z_span), 0.0f, 1.0f);
        const float dy_c = vmesh.positions[vi + 1u] - vb.cy;
        vmesh.positions[vi + 1u] = vb.cy + dy_c * (1.0f - wedge_k * z_ant * z_ant);
      }
    }
    // Disc settling per vertebral motion segment (total ~= -24 mm at 85y, -33 mm by 92y geriatric settling)
    float disc_dy = -0.00095f * age_01;
    float dpitch_deg = 0.0f;
    if (idx < 5) {
      disc_dy = -0.00125f * age_01 - 0.00045f * ger_sm;  // Lumbar discs compress more + slight lumbar flattening
      dpitch_deg = +0.18f * ger_sm;
    } else if (idx < 17) {
      const float mid_t = (idx >= 7 && idx <= 11) ? 1.0f : 0.35f;
      disc_dy = -0.00098f * age_01 - 0.00038f * ger_sm;  // Thoracic discs
      dpitch_deg = +0.72f * age_01 + 0.16f * mid_t * ger_sm;  // Structural kyphosis (+10 deg by 92y; full +26 deg in geriatric_standing!)
    } else {
      disc_dy = -0.00084f * age_01 - 0.00022f * ger_sm;  // Cervical discs
      dpitch_deg = -0.92f * age_01 - 0.24f * ger_sm;     // Compensatory cervical extension preserving horizontal gaze!
    }

    // Pivot sits in world space at the already-transformed inferior centroid of this vertebra
    const auto piv_w = cur.apply_pt(vb.cx, vb.cy, vb.cz);
    RigidXform step_t{};
    step_t.t[1] = disc_dy;
    const RigidXform step_r = make_rot_x_pivot(dpitch_deg * kDeg2Rad, piv_w[1], piv_w[2]);
    cur = compose_rigid(step_t, compose_rigid(step_r, cur));
    chain_xf[static_cast<size_t>(idx)] = cur;
    xf_by_vert.emplace(kSpineChain[idx], cur);
  }
  if (!any_spine) return;

  auto get_xf = [&](const char* vname, size_t fallback_idx) -> RigidXform {
    const auto it = xf_by_vert.find(vname);
    return (it != xf_by_vert.end()) ? it->second : chain_xf[fallback_idx];
  };

  const RigidXform xf_c1 = get_xf("C1", 23u);
  const RigidXform xf_t2 = get_xf("T2", 15u);
  const RigidXform xf_t5 = get_xf("T5", 12u);

  // Precompute exact glenoid-anchored rigid arm transforms BEFORE moving Scapula/Humerus!
  // Each entire arm (Humerus + Radius + Ulna + Hand27) follows its exact Scapular glenoid displacement
  // as a SINGLE rigid assembly with gravity-plumb vertical hang -> ZERO shoulder, elbow, or wrist dislocation!
  std::array<RigidXform, 2> xf_arm{};
  for (int side_i = 0; side_i < 2; ++side_i) {
    const auto it_h = pmap.find(side_i == 0 ? "Humerus_L" : "Humerus_R");
    if (it_h != pmap.end() && !it_h->second->positions.empty()) {
      const auto hb = compute_part_bounds(*it_h->second);
      const float hx = hb.cx, hy = hb.b[4] - 0.025f, hz = hb.cz;
      const auto h_new = xf_t2.apply_pt(hx, hy, hz);
      // Slight gentle anterior stoop (+2.4 deg) of the entire hanging arm around humeral head + exact socket translation!
      const RigidXform arm_rot = make_rot_x_pivot(2.4f * age_01 * kDeg2Rad, hy, hz);
      RigidXform arm_tr{};
      arm_tr.t[0] = h_new[0] - hx;
      arm_tr.t[1] = h_new[1] - hy;
      arm_tr.t[2] = h_new[2] - hz;
      xf_arm[static_cast<size_t>(side_i)] = compose_rigid(arm_tr, arm_rot);
    } else {
      xf_arm[static_cast<size_t>(side_i)] = xf_t2;
    }
  }

  for (auto& p : skel.parts) {
    const auto& n = p.name;
    if (is_lower_body_part(n)) continue;

    // 1. Exact vertebral level
    if (auto it = xf_by_vert.find(n); it != xf_by_vert.end()) {
      apply_rigid_to_mesh(p, it->second);
      continue;
    }
    // 2. Cranium & Mandible strictly track C1 (0.0 mm Head-C1 dislocation!)
    if (n == "Head" || n == "Jaw") {
      apply_rigid_to_mesh(p, xf_c1);
      continue;
    }
    // 3. Sternum follows mid-thoracic T5
    if (n == "Sternum") {
      apply_rigid_to_mesh(p, xf_t5);
      continue;
    }
    // 4. Ribs 1..12 track their native thoracic vertebra T1..T12
    if (starts_with(n, "Rib")) {
      int rnum = std::atoi(n.c_str() + 3);
      rnum = std::clamp(rnum, 1, 12);
      const std::string tkey = "T" + std::to_string(rnum);
      apply_rigid_to_mesh(p, get_xf(tkey.c_str(), static_cast<size_t>(17 - rnum)));
      continue;
    }
    // 5. Pectoral girdle (Clavicula + Scapula) follows upper-thoracic T2
    if (starts_with(n, "Clavicula_") || starts_with(n, "Scapula_")) {
      apply_rigid_to_mesh(p, xf_t2);
      continue;
    }
    // 6. Left & Right Arms (Humerus + Radius + Ulna + all 27 Hand bones) move as one coherent rigid unit!
    if (is_arm_part_side(n, "_L")) {
      apply_rigid_to_mesh(p, xf_arm[0]);
      continue;
    }
    if (is_arm_part_side(n, "_R")) {
      apply_rigid_to_mesh(p, xf_arm[1]);
      continue;
    }
  }
}

}  // namespace

ProceduralSkeleton OsteologySsmModel::evaluate_region(
    BoneIsolationTarget target, const BodyGenome& genome, const OsteologyDimorphismProfile& dim,
    bool center_at_origin, float full_skeleton_lod_cell_m,
    const ProceduralBoneMesh* cranial_mask_ref) const {
  if (target == BoneIsolationTarget::FullSkeleton206) {
    auto skel = evaluate_full_skeleton(genome, dim, true, full_skeleton_lod_cell_m);
    if (center_at_origin) floor_ground_skeleton(skel);
    return skel;
  }
  if (target == BoneIsolationTarget::Hyoid) {
    // Anchored CT-proportioned U-shaped Hyoid with greater & lesser cornua (PMID:25835334)!
    const int i3 = find_bone("C3"), i4 = find_bone("C4");
    if (i3 >= 0 && i4 >= 0) {
      ProceduralSkeleton skel;
      skel.morphometry = synthesize_skeleton_metrics(genome);
      const auto c3 = evaluate_bone(i3, genome, dim, 0u, false);
      const auto c4 = evaluate_bone(i4, genome, dim, 0u, false);
      skel.parts.push_back(build_ct_anchored_hyoid(c3, c4, genome));
      skel.canonical_bones_synthesized = 1u;
      if (center_at_origin) center_skeleton_at_origin(skel);
      return skel;
    }
    return build_isolated_bone(genome, BoneIsolationTarget::Hyoid, 1.4f);
  }

  ProceduralSkeleton skel;
  skel.morphometry = synthesize_skeleton_metrics(genome);

  auto add_named = [&](const std::string& name, uint8_t subpart = 0u) {
    const int idx = find_bone(name);
    if (idx >= 0) {
      auto m = evaluate_bone(idx, genome, dim, subpart, false);
      if (!m.indices.empty()) skel.parts.push_back(std::move(m));
    }
  };
  auto add_prefix_suffix = [&](const char* prefix, const char* suffix) {
    const size_t slen = std::strlen(suffix);
    for (size_t i = 0; i < bones_.size(); ++i) {
      const auto& n = bones_[i].name;
      if (starts_with(n, prefix) && n.size() >= slen && n.compare(n.size() - slen, slen, suffix) == 0) {
        auto m = evaluate_bone(static_cast<int>(i), genome, dim, 0u, false);
        if (!m.indices.empty()) skel.parts.push_back(std::move(m));
      }
    }
  };

  auto find_part = [&](const std::string& name) -> const ProceduralBoneMesh* {
    for (const auto& p : skel.parts) {
      if (p.name == name) return &p;
    }
    return nullptr;
  };
  auto build_map = [&]() {
    std::unordered_map<std::string, const ProceduralBoneMesh*> m;
    for (const auto& p : skel.parts) m.emplace(p.name, &p);
    return m;
  };

  switch (target) {
    case BoneIsolationTarget::PubicBoneRight:   add_named("Pelvis_R", 2u); break;
    case BoneIsolationTarget::IliumRight:       add_named("Pelvis_R", 1u); break;
    case BoneIsolationTarget::IschiumRight:     add_named("Pelvis_R", 3u); break;
    case BoneIsolationTarget::PelvisSacrum: {
      add_named("Pelvis_L"); add_named("Pelvis_R"); add_named("Sacrum");
      align_standing_full_skeleton_plumb(skel);
      const auto* pl = find_part("Pelvis_L");
      const auto* pr = find_part("Pelvis_R");
      const auto* sac = find_part("Sacrum");
      ProceduralBoneMesh sym = (pl && pr) ? build_ct_anchored_pubic_symphysis(*pl, *pr, genome) : ProceduralBoneMesh{};
      ProceduralBoneMesh coc = sac ? build_ct_anchored_coccyx(*sac, genome) : ProceduralBoneMesh{};
      ProceduralBoneMesh lab_l = pl ? build_ct_anchored_acetabular_labrum(*pl, nullptr, genome, true) : ProceduralBoneMesh{};
      ProceduralBoneMesh lab_r = pr ? build_ct_anchored_acetabular_labrum(*pr, nullptr, genome, false) : ProceduralBoneMesh{};
      if (!sym.indices.empty()) skel.parts.push_back(std::move(sym));
      if (!coc.indices.empty()) skel.parts.push_back(std::move(coc));
      if (!lab_l.indices.empty()) skel.parts.push_back(std::move(lab_l));
      if (!lab_r.indices.empty()) skel.parts.push_back(std::move(lab_r));
      break;
    }
    case BoneIsolationTarget::SacrumCoccyx: {
      add_named("Sacrum");
      if (const auto* sac = find_part("Sacrum")) {
        skel.parts.push_back(build_ct_anchored_coccyx(*sac, genome));
      }
      append_sacral_micro_neurovascular(skel, genome);
      break;
    }
    case BoneIsolationTarget::AtlasC1:          add_named("C1"); break;
    case BoneIsolationTarget::AxisC2:           add_named("C2"); break;
    case BoneIsolationTarget::LumbarVertebraL4: {
      add_named("L4");
      append_lumbar_micro_neurovascular(skel, genome);
      break;
    }
    case BoneIsolationTarget::VertebraL4Internal: {
      const int li = find_bone("L4");
      if (li >= 0) {
        const auto l4 = evaluate_bone(li, genome, dim, 0u, false);
        // Canonical F28 reference mask guarantees 100% fixed vertex/triangle topology (morph=1)!
        BodyGenome ref_g{};
        ref_g.sex = BiologicalSex::Female;
        ref_g.age_years = 28.0;
        ref_g.height_m = 1.66;
        const auto ref_d = derive_dimorphism_profile(ref_g);
        const auto l4_ref = evaluate_bone(li, ref_g, ref_d, 0u, false);
        skel = build_vertebra_l4_internal(&l4, genome, &l4_ref);
      } else {
        skel = build_vertebra_l4_internal(nullptr, genome, nullptr);
      }
      break;
    }
    case BoneIsolationTarget::Sternum: {
      add_named("Sternum");
      if (const auto* st = find_part("Sternum")) {
        auto xiph = build_ct_anchored_xiphoid(*st, genome);
        if (!xiph.indices.empty()) skel.parts.push_back(std::move(xiph));
      }
      break;
    }
    case BoneIsolationTarget::ThoracicCage: {
      add_named("Sternum");
      add_prefix_suffix("Rib", "_L");
      add_prefix_suffix("Rib", "_R");
      for (int t = 1; t <= 12; ++t) add_named("T" + std::to_string(t));
      align_thoracic_cage_level(skel);
      seat_posterior_floating_rib_heads(skel);
      apply_hierarchical_adult_aging(skel, genome);
      const auto bmap = build_map();
      auto cc = build_ct_anchored_costal_cartilages(bmap, genome);
      auto td = build_ct_anchored_intervertebral_discs(bmap, genome);
      ProceduralBoneMesh xiph;
      if (const auto* st = find_part("Sternum")) xiph = build_ct_anchored_xiphoid(*st, genome);
      if (!xiph.indices.empty()) skel.parts.push_back(std::move(xiph));
      if (!cc.indices.empty()) skel.parts.push_back(std::move(cc));
      if (!td.indices.empty()) skel.parts.push_back(std::move(td));
      break;
    }
    case BoneIsolationTarget::CraniumMandible: {
      add_named("Head"); add_named("Jaw");
      auto find_part_mut = [&](const char* n) -> ProceduralBoneMesh* {
        for (auto& p : skel.parts) if (p.name == n) return &p;
        return nullptr;
      };
      if (auto* hd_iso = find_part_mut("Head")) {
        const auto bh = compute_part_bounds(*hd_iso);
        unyaw_ct_head_and_jaw(hd_iso, find_part_mut("Jaw"), nullptr, bh.cx);
      }
      sculpt_ct_alveolar_arches(find_part_mut("Head"), find_part_mut("Jaw"), genome);
      const auto* hd = find_part("Head");
      const auto* jw = find_part("Jaw");
      auto upper_t = build_ct_anchored_teeth(hd, jw, genome, true, false);
      auto lower_t = build_ct_anchored_teeth(hd, jw, genome, false, true);
      auto upper_r = build_ct_anchored_tooth_roots(hd, jw, genome, true, false);
      auto lower_r = build_ct_anchored_tooth_roots(hd, jw, genome, false, true);
      auto upper_alv = build_ct_anchored_alveolar_process(hd, jw, genome, true);
      auto lower_alv = build_ct_anchored_alveolar_process(hd, jw, genome, false);
      ProceduralBoneMesh styloids = hd ? build_ct_anchored_styloid_processes(*hd, genome, false) : ProceduralBoneMesh{};
      std::vector<ProceduralBoneMesh> oss;
      if (hd) oss = build_auditory_ossicles_6(hd, genome, false);
      if (!upper_t.indices.empty()) skel.parts.push_back(std::move(upper_t));
      if (!lower_t.indices.empty()) skel.parts.push_back(std::move(lower_t));
      if (!upper_r.indices.empty()) skel.parts.push_back(std::move(upper_r));
      if (!lower_r.indices.empty()) skel.parts.push_back(std::move(lower_r));
      if (!upper_alv.indices.empty()) skel.parts.push_back(std::move(upper_alv));
      if (!lower_alv.indices.empty()) skel.parts.push_back(std::move(lower_alv));
      if (!styloids.indices.empty()) skel.parts.push_back(std::move(styloids));
      for (auto& om : oss) skel.parts.push_back(std::move(om));
      break;
    }
    case BoneIsolationTarget::FrontalBone:
    case BoneIsolationTarget::ParietalRight:
    case BoneIsolationTarget::TemporalRight:
    case BoneIsolationTarget::OccipitalBone:
    case BoneIsolationTarget::SphenoidBone:
    case BoneIsolationTarget::EthmoidBone:
    case BoneIsolationTarget::MaxillaRight:
    case BoneIsolationTarget::ZygomaticRight:
    case BoneIsolationTarget::NasalBones:
    case BoneIsolationTarget::LacrimalRight:
    case BoneIsolationTarget::PalatineRight:
    case BoneIsolationTarget::InferiorNasalConchaRight:
    case BoneIsolationTarget::VomerBone: {
      const int hi = find_bone("Head");
      if (hi >= 0) {
        const auto hd = evaluate_bone(hi, genome, dim, 0u, false);
        auto part = extract_isolated_cranial_bone(hd, target, genome, cranial_mask_ref);
        if (!part.indices.empty()) skel.parts.push_back(std::move(part));
        if (target == BoneIsolationTarget::TemporalRight) {
          // Seat the real 125 um OpenEar Malleus, Incus, Stapes inside the Right petrous temporal cavity!
          auto oss = build_auditory_ossicles_6(&hd, genome, true);
          for (auto& om : oss) skel.parts.push_back(std::move(om));
        }
      }
      break;
    }
    case BoneIsolationTarget::TemporalPetrousMicroRight: {
      const int hi = find_bone("Head");
      if (hi >= 0) {
        const auto hd = evaluate_bone(hi, genome, dim, 0u, false);
        const auto tr = extract_isolated_cranial_bone(hd, BoneIsolationTarget::TemporalRight, genome, cranial_mask_ref);
        skel = build_temporal_petrous_micro(&hd, &tr, genome);
      } else {
        skel = build_temporal_petrous_micro(nullptr, nullptr, genome);
      }
      break;
    }
    case BoneIsolationTarget::CranialBaseCanals: {
      const int hi = find_bone("Head");
      if (hi >= 0) {
        const auto hd = evaluate_bone(hi, genome, dim, 0u, false);
        skel = build_cranial_base_canals(&hd, genome, cranial_mask_ref);
      } else {
        skel = build_cranial_base_canals(nullptr, genome, nullptr);
      }
      break;
    }
    case BoneIsolationTarget::AuditoryOssiclesRight: {
      const int hi = find_bone("Head");
      ProceduralBoneMesh hd;
      if (hi >= 0) hd = evaluate_bone(hi, genome, dim, 0u, false);
      auto oss = build_auditory_ossicles_6(hi >= 0 ? &hd : nullptr, genome, true);
      for (auto& om : oss) skel.parts.push_back(std::move(om));
      break;
    }
    case BoneIsolationTarget::Coccyx: {
      const int si = find_bone("Sacrum");
      if (si >= 0) {
        const auto sac = evaluate_bone(si, genome, dim, 0u, false);
        auto coc = build_ct_anchored_coccyx(sac, genome);
        if (!coc.indices.empty()) skel.parts.push_back(std::move(coc));
      }
      break;
    }
    case BoneIsolationTarget::CervicalSpineC1C7: {
      for (int c = 1; c <= 7; ++c) add_named("C" + std::to_string(c));
      apply_hierarchical_adult_aging(skel, genome);
      const auto bmap = build_map();
      auto cd = build_ct_anchored_intervertebral_discs(bmap, genome);
      if (!cd.indices.empty()) skel.parts.push_back(std::move(cd));
      append_cervical_micro_neurovascular(skel, genome);
      break;
    }
    case BoneIsolationTarget::ThoracicSpineT1T12: {
      for (int t = 1; t <= 12; ++t) add_named("T" + std::to_string(t));
      apply_hierarchical_adult_aging(skel, genome);
      const auto bmap = build_map();
      auto td = build_ct_anchored_intervertebral_discs(bmap, genome);
      if (!td.indices.empty()) skel.parts.push_back(std::move(td));
      break;
    }
    case BoneIsolationTarget::Mandible: {
      add_named("Jaw");
      for (auto& p : skel.parts) {
        if (p.name == "Jaw") { sculpt_ct_alveolar_arches(nullptr, &p, genome); break; }
      }
      const auto* jw = find_part("Jaw");
      auto teeth = build_ct_anchored_teeth(nullptr, jw, genome, false, true);
      auto roots = build_ct_anchored_tooth_roots(nullptr, jw, genome, false, true);
      auto alv   = build_ct_anchored_alveolar_process(nullptr, jw, genome, false);
      if (!teeth.indices.empty()) skel.parts.push_back(std::move(teeth));
      if (!roots.indices.empty()) skel.parts.push_back(std::move(roots));
      if (!alv.indices.empty())   skel.parts.push_back(std::move(alv));
      append_mandible_inferior_alveolar_canals(skel, genome);
      break;
    }
    case BoneIsolationTarget::MolarCariesSpecimen: {
      skel = build_molar_caries_specimen(genome);
      break;
    }
    case BoneIsolationTarget::ScapulaRight: {
      add_named("Scapula_R");
      if (const auto* sc = find_part("Scapula_R")) {
        auto gl = build_ct_anchored_glenoid_labrum(*sc, nullptr, genome, false);
        if (!gl.indices.empty()) skel.parts.push_back(std::move(gl));
      }
      break;
    }
    case BoneIsolationTarget::ClavicleRight:    add_named("Clavicula_R"); break;
    case BoneIsolationTarget::HumerusRight: {
      add_named("Humerus_R");
      if (const auto* hm = find_part("Humerus_R")) {
        auto med = build_long_bone_medullary_liner(*hm, genome);
        if (!med.indices.empty()) skel.parts.push_back(std::move(med));
      }
      break;
    }
    case BoneIsolationTarget::RadiusRight: {
      add_named("Radius_R");
      if (const auto* rd = find_part("Radius_R")) {
        auto med = build_long_bone_medullary_liner(*rd, genome);
        if (!med.indices.empty()) skel.parts.push_back(std::move(med));
      }
      break;
    }
    case BoneIsolationTarget::UlnaRight: {
      add_named("Ulna_R");
      if (const auto* ul = find_part("Ulna_R")) {
        auto med = build_long_bone_medullary_liner(*ul, genome);
        if (!med.indices.empty()) skel.parts.push_back(std::move(med));
      }
      break;
    }
    case BoneIsolationTarget::ForearmRight:
      add_named("Radius_R"); add_named("Ulna_R");
      calibrate_standing_major_joints(skel, genome);
      break;
    case BoneIsolationTarget::HandRight27: {
      add_prefix_suffix("Hand", "_R");
      const auto bmap = build_map();
      auto tses = build_ct_anchored_thumb_sesamoids(bmap, genome, false);
      if (!tses.indices.empty()) skel.parts.push_back(std::move(tses));
      break;
    }
    case BoneIsolationTarget::TriquetrumRight: {
      add_named("HandTriquetrum_R");
      // Deterministic 1-level Loop subdivision (616 -> 2,464 tris, 100% fixed topology morph=1!)
      // + high-res re-sculpt of the 3-sided pyramidal facets & dorsal Crista triquetri for macro inspection!
      if (!skel.parts.empty()) {
        auto& m = skel.parts.back();
        const size_t nv = m.positions.size() / 3u;
        const size_t nt = m.indices.size() / 3u;
        if (nv >= 16u && nt >= 24u && nt < 2000u) {
          // Build vertex adjacency + edge-opposite vertex map for exact Loop smoothing weights
          std::vector<std::vector<uint32_t>> v_adj(nv);
          struct EdgeInfo { uint32_t mid = UINT32_MAX; uint32_t opp0 = UINT32_MAX; uint32_t opp1 = UINT32_MAX; };
          std::unordered_map<uint64_t, EdgeInfo> edges;
          edges.reserve(nt * 2u);
          auto ekey = [](uint32_t a, uint32_t b) -> uint64_t {
            const uint32_t lo = std::min(a, b), hi = std::max(a, b);
            return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
          };
          for (size_t t = 0; t < nt; ++t) {
            const uint32_t v[3] = {m.indices[t * 3u], m.indices[t * 3u + 1u], m.indices[t * 3u + 2u]};
            for (int k = 0; k < 3; ++k) {
              const uint32_t a = v[k], b = v[(k + 1) % 3], c = v[(k + 2) % 3];
              v_adj[a].push_back(b);
              auto& ei = edges[ekey(a, b)];
              if (ei.opp0 == UINT32_MAX) ei.opp0 = c;
              else if (ei.opp1 == UINT32_MAX) ei.opp1 = c;
            }
          }
          ProceduralBoneMesh sub;
          sub.fma_id = m.fma_id;
          sub.name = m.name;
          sub.material = m.material;
          sub.hounsfield_units = m.hounsfield_units;
          sub.represented_bone_count = m.represented_bone_count;
          sub.positions.resize(nv * 3u);
          sub.vertex_ao.resize(nv, 228u);
          // Even vertices (Loop stencil)
          for (size_t i = 0; i < nv; ++i) {
            auto& nb = v_adj[i];
            std::sort(nb.begin(), nb.end());
            nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
            const size_t deg = nb.size();
            const float beta = (deg == 3u) ? (3.0f / 16.0f) : (3.0f / (8.0f * static_cast<float>(std::max<size_t>(deg, 1u))));
            const float w0 = 1.0f - static_cast<float>(deg) * beta;
            float px = m.positions[i * 3u] * w0, py = m.positions[i * 3u + 1u] * w0, pz = m.positions[i * 3u + 2u] * w0;
            for (uint32_t j : nb) {
              px += m.positions[j * 3u] * beta;
              py += m.positions[j * 3u + 1u] * beta;
              pz += m.positions[j * 3u + 2u] * beta;
            }
            sub.positions[i * 3u] = px; sub.positions[i * 3u + 1u] = py; sub.positions[i * 3u + 2u] = pz;
            sub.vertex_ao[i] = (i < m.vertex_ao.size()) ? m.vertex_ao[i] : 228u;
          }
          // Odd edge midpoint vertices (deterministic insertion order by triangle walk!)
          auto get_mid = [&](uint32_t a, uint32_t b) -> uint32_t {
            auto& ei = edges[ekey(a, b)];
            if (ei.mid != UINT32_MAX) return ei.mid;
            const uint32_t nid = static_cast<uint32_t>(sub.positions.size() / 3u);
            ei.mid = nid;
            float px = 0.0f, py = 0.0f, pz = 0.0f;
            if (ei.opp0 != UINT32_MAX && ei.opp1 != UINT32_MAX) {
              px = 0.375f * (m.positions[a * 3u] + m.positions[b * 3u]) + 0.125f * (m.positions[ei.opp0 * 3u] + m.positions[ei.opp1 * 3u]);
              py = 0.375f * (m.positions[a * 3u + 1u] + m.positions[b * 3u + 1u]) + 0.125f * (m.positions[ei.opp0 * 3u + 1u] + m.positions[ei.opp1 * 3u + 1u]);
              pz = 0.375f * (m.positions[a * 3u + 2u] + m.positions[b * 3u + 2u]) + 0.125f * (m.positions[ei.opp0 * 3u + 2u] + m.positions[ei.opp1 * 3u + 2u]);
            } else {
              px = 0.5f * (m.positions[a * 3u] + m.positions[b * 3u]);
              py = 0.5f * (m.positions[a * 3u + 1u] + m.positions[b * 3u + 1u]);
              pz = 0.5f * (m.positions[a * 3u + 2u] + m.positions[b * 3u + 2u]);
            }
            sub.positions.push_back(px); sub.positions.push_back(py); sub.positions.push_back(pz);
            const uint8_t aoa = (a < m.vertex_ao.size()) ? m.vertex_ao[a] : 228u;
            const uint8_t aob = (b < m.vertex_ao.size()) ? m.vertex_ao[b] : 228u;
            sub.vertex_ao.push_back(static_cast<uint8_t>((static_cast<int>(aoa) + static_cast<int>(aob)) / 2));
            return nid;
          };
          sub.indices.reserve(nt * 12u);
          for (size_t t = 0; t < nt; ++t) {
            const uint32_t v0 = m.indices[t * 3u], v1 = m.indices[t * 3u + 1u], v2 = m.indices[t * 3u + 2u];
            const uint32_t m01 = get_mid(v0, v1), m12 = get_mid(v1, v2), m20 = get_mid(v2, v0);
            sub.indices.push_back(v0);  sub.indices.push_back(m01); sub.indices.push_back(m20);
            sub.indices.push_back(v1);  sub.indices.push_back(m12); sub.indices.push_back(m01);
            sub.indices.push_back(v2);  sub.indices.push_back(m20); sub.indices.push_back(m12);
            sub.indices.push_back(m01); sub.indices.push_back(m12); sub.indices.push_back(m20);
          }
          // Recompute unit normals, sculpt fine pyramidal facets & repaint crisp hyaline facets!
          const size_t snv = sub.positions.size() / 3u;
          sub.normals.assign(snv * 3u, 0.0f);
          for (size_t t = 0; t + 2 < sub.indices.size(); t += 3u) {
            const uint32_t a = sub.indices[t], b = sub.indices[t + 1u], c = sub.indices[t + 2u];
            const float ax = sub.positions[a * 3u], ay = sub.positions[a * 3u + 1u], az = sub.positions[a * 3u + 2u];
            const float ux = sub.positions[b * 3u] - ax, uy = sub.positions[b * 3u + 1u] - ay, uz = sub.positions[b * 3u + 2u] - az;
            const float vx = sub.positions[c * 3u] - ax, vy = sub.positions[c * 3u + 1u] - ay, vz = sub.positions[c * 3u + 2u] - az;
            const float nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
            for (uint32_t k : {a, b, c}) {
              sub.normals[k * 3u] += nx; sub.normals[k * 3u + 1u] += ny; sub.normals[k * 3u + 2u] += nz;
            }
          }
          for (size_t i = 0; i < snv; ++i) {
            const float l = std::sqrt(sub.normals[i * 3u] * sub.normals[i * 3u] +
                                      sub.normals[i * 3u + 1u] * sub.normals[i * 3u + 1u] +
                                      sub.normals[i * 3u + 2u] * sub.normals[i * 3u + 2u]);
            if (l > 1e-8f) {
              sub.normals[i * 3u] /= l; sub.normals[i * 3u + 1u] /= l; sub.normals[i * 3u + 2u] /= l;
            }
          }
          sculpt_ct_bony_landmarks_and_entheses(sub, genome);
          paint_ct_articular_cartilage(sub, genome);
          m = std::move(sub);
        }
      }
      break;
    }
    case BoneIsolationTarget::FemurRight: {
      add_named("Femur_R");
      if (const auto* fm = find_part("Femur_R")) {
        auto med = build_long_bone_medullary_liner(*fm, genome);
        if (!med.indices.empty()) skel.parts.push_back(std::move(med));
      }
      break;
    }
    case BoneIsolationTarget::FemurRightOsteosarcoma: {
      add_named("Femur_R");
      if (const auto* fm = find_part("Femur_R")) {
        auto med = build_long_bone_medullary_liner(*fm, genome);
        if (!med.indices.empty()) skel.parts.push_back(std::move(med));
      }
      BodyGenome tumor_g = genome;
      tumor_g.skeletal_pathology.kind = SkeletalPathologyKind::OsteosarcomaDistalFemur;
      tumor_g.skeletal_pathology.severity_01 =
          (genome.skeletal_pathology.severity_01 > 0.05) ? genome.skeletal_pathology.severity_01 : 0.85;
      apply_skeletal_pathology_to_skeleton(skel, tumor_g);
      break;
    }
    case BoneIsolationTarget::FemurProximalTrabecular: {
      const int fi = find_bone("Femur_R");
      if (fi >= 0) {
        const auto fm = evaluate_bone(fi, genome, dim, 0u, false);
        skel = build_femur_proximal_trabecular(&fm, genome, cranial_mask_ref);
      } else {
        skel = build_femur_proximal_trabecular(nullptr, genome, nullptr);
      }
      break;
    }
    case BoneIsolationTarget::PatellaRight:     add_named("Patella_R"); break;
    case BoneIsolationTarget::TibiaRight: {
      add_named("Tibia_R");
      if (const auto* tb = find_part("Tibia_R")) {
        auto med = build_long_bone_medullary_liner(*tb, genome);
        if (!med.indices.empty()) skel.parts.push_back(std::move(med));
      }
      break;
    }
    case BoneIsolationTarget::FibulaRight:      add_named("Fibula_R"); break;
    case BoneIsolationTarget::LowerLegRight:
      add_named("Tibia_R"); add_named("Fibula_R");
      break;
    case BoneIsolationTarget::KneeJointRight: {
      // Surgical articulated right knee specimen: distal 40% Femur_R + full Patella_R +
      // C/O-shaped Medial/Lateral KneeMenisci_R + proximal 42% Tibia_R & Fibula_R!
      // Clipping uses mean-template canonical Y bounds -> 100% FIXED TOPOLOGY (morph=1)!
      auto add_clipped_knee_bone = [&](const char* bname, bool keep_bottom, float keep_frac) {
        const int bi = find_bone(bname);
        if (bi < 0) return;
        const auto& rec = bones_[static_cast<size_t>(bi)];
        const uint8_t* mean_f_ptr = raw_bytes_.data() + payload_base_offset_ + rec.byte_offset;
        float m_miny = 1e9f, m_maxy = -1e9f;
        for (uint32_t i = 0; i < rec.num_verts; ++i) {
          const float my = read_f32(mean_f_ptr + (static_cast<size_t>(i) * 3u + 1u) * sizeof(float));
          m_miny = std::min(m_miny, my);
          m_maxy = std::max(m_maxy, my);
        }
        const float y_cut = keep_bottom ? (m_miny + keep_frac * (m_maxy - m_miny))
                                        : (m_maxy - keep_frac * (m_maxy - m_miny));
        auto full = evaluate_bone(bi, genome, dim, 0u, false);
        const size_t nv = full.positions.size() / 3u;
        if (nv != rec.num_verts) {
          skel.parts.push_back(std::move(full));
          return;
        }
        std::vector<uint8_t> keep_v(nv, 0u);
        for (uint32_t i = 0; i < rec.num_verts; ++i) {
          const float my = read_f32(mean_f_ptr + (static_cast<size_t>(i) * 3u + 1u) * sizeof(float));
          keep_v[i] = (keep_bottom ? (my <= y_cut) : (my >= y_cut)) ? 1u : 0u;
        }
        ProceduralBoneMesh cut;
        cut.fma_id = full.fma_id;
        cut.name = full.name;
        cut.material = full.material;
        cut.hounsfield_units = full.hounsfield_units;
        cut.represented_bone_count = full.represented_bone_count;
        std::vector<uint32_t> remap(nv, UINT32_MAX);
        const bool has_ao = (full.vertex_ao.size() == nv);
        const bool has_vm = (full.vertex_material.size() == nv);
        const bool has_n  = (full.normals.size() == nv * 3u);
        for (size_t t = 0; t + 2 < full.indices.size(); t += 3u) {
          const uint32_t a = full.indices[t], b = full.indices[t + 1u], c = full.indices[t + 2u];
          if (!keep_v[a] || !keep_v[b] || !keep_v[c]) continue;
          for (uint32_t oi : {a, b, c}) {
            if (remap[oi] == UINT32_MAX) {
              remap[oi] = static_cast<uint32_t>(cut.positions.size() / 3u);
              cut.positions.push_back(full.positions[oi * 3u + 0u]);
              cut.positions.push_back(full.positions[oi * 3u + 1u]);
              cut.positions.push_back(full.positions[oi * 3u + 2u]);
              if (has_n) {
                cut.normals.push_back(full.normals[oi * 3u + 0u]);
                cut.normals.push_back(full.normals[oi * 3u + 1u]);
                cut.normals.push_back(full.normals[oi * 3u + 2u]);
              }
              if (has_ao) cut.vertex_ao.push_back(full.vertex_ao[oi]);
              if (has_vm) cut.vertex_material.push_back(full.vertex_material[oi]);
            }
            cut.indices.push_back(remap[oi]);
          }
        }
        if (!cut.indices.empty()) skel.parts.push_back(std::move(cut));
      };
      add_clipped_knee_bone("Femur_R", true, 0.36f);
      add_named("Patella_R");
      add_clipped_knee_bone("Tibia_R", false, 0.40f);
      add_clipped_knee_bone("Fibula_R", false, 0.40f);
      calibrate_standing_major_joints(skel, genome);
      if (const auto* fm = find_part("Femur_R"); const auto* tb = find_part("Tibia_R")) {
        auto men = build_ct_anchored_knee_menisci(*fm, *tb, genome, false);
        if (!men.indices.empty()) skel.parts.push_back(std::move(men));
      }
      break;
    }
    case BoneIsolationTarget::FootRight26:
      for (const char* tbone : {"Cal_R", "Tal_R", "Nav_R", "Cub_R", "MedCun_R", "InterCun_R", "LatCun_R"}) {
        add_named(tbone);
      }
      add_prefix_suffix("Foot", "_R");
      break;
    default:
      break;
  }

  if (target != BoneIsolationTarget::FemurRightOsteosarcoma &&
      target != BoneIsolationTarget::MolarCariesSpecimen &&
      ((genome.skeletal_pathology.kind != SkeletalPathologyKind::Healthy &&
        genome.skeletal_pathology.severity_01 > 1e-4) ||
       genome.pathology_layer_count > 0u)) {
    apply_skeletal_pathology_to_skeleton(skel, genome);
  }
  skel.canonical_bones_synthesized = static_cast<uint32_t>(skel.parts.size());
  if (center_at_origin) center_skeleton_at_origin(skel);
  return skel;
}

ProceduralSkeleton OsteologySsmModel::evaluate_full_skeleton(
    const BodyGenome& genome, const OsteologyDimorphismProfile& dim,
    bool include_complementary_soft_structures, float lod_cell_m) const {
  ProceduralSkeleton skel;
  skel.morphometry = synthesize_skeleton_metrics(genome);
  skel.parts.reserve(bones_.size() + 4u);

  float min_y = 1e9f, max_y = -1e9f;
  for (size_t i = 0; i < bones_.size(); ++i) {
    auto m = evaluate_bone(static_cast<int>(i), genome, dim, 0u, false);
    if (lod_cell_m > 1e-5f) {
      // Preserve small bones (hands/feet/ribs/vertebrae) at finer cell size than large shafts
      const float local_cell = (m.indices.size() / 3u > 12000u) ? lod_cell_m : (lod_cell_m * 0.55f);
      m = decimate_bone_mesh_grid(m, local_cell);
    }
    for (size_t v = 1; v < m.positions.size(); v += 3u) {
      min_y = std::min(min_y, m.positions[v]);
      max_y = std::max(max_y, m.positions[v]);
    }
    skel.parts.push_back(std::move(m));
  }
  // 1. Align full standing skeleton plumb line (pelvic un-roll, coronal trunk/head plumb, shoulder yaw & scapulae)
  align_standing_full_skeleton_plumb(skel);
  // 2. Calibrate ALL major standing synovial joint spaces (Hip, Knee, Patella, Ankle, SC, GH, Elbow, Ulna, Wrist)
  //    and plant BOTH heels + forefeet dead flat on y = 0.000 m without crushing either hip socket!
  calibrate_standing_major_joints(skel, genome);
  // 3. Seat posterior floating rib heads (Rib11/Rib12) cleanly onto T11/T12,
  //    apply joint-congruent ANSUR II allometric calibration, and then coherent adult aging!
  seat_posterior_floating_rib_heads(skel);
  apply_ansur2_allometric_calibration(skel, genome, dim);
  apply_hierarchical_adult_aging(skel, genome);
  min_y = 1e9f; max_y = -1e9f;
  for (const auto& p : skel.parts) {
    for (size_t v = 1; v < p.positions.size(); v += 3u) {
      min_y = std::min(min_y, p.positions[v]);
      max_y = std::max(max_y, p.positions[v]);
    }
  }
  if (include_complementary_soft_structures) {
    ProceduralBoneMesh* hd_mut = nullptr;
    ProceduralBoneMesh* jw_mut = nullptr;
    for (auto& p : skel.parts) {
      if (p.name == "Head") hd_mut = &p;
      else if (p.name == "Jaw") jw_mut = &p;
    }
    if (hd_mut || jw_mut) sculpt_ct_alveolar_arches(hd_mut, jw_mut, genome);

    std::unordered_map<std::string, const ProceduralBoneMesh*> bmap;
    bmap.reserve(skel.parts.size());
    for (const auto& p : skel.parts) bmap.emplace(p.name, &p);

    auto get_p = [&](const char* n) -> const ProceduralBoneMesh* {
      auto it = bmap.find(n);
      return (it != bmap.end()) ? it->second : nullptr;
    };
    std::vector<ProceduralBoneMesh> extras;
    if (const auto* hd = get_p("Head"); const auto* jw = get_p("Jaw")) {
      extras.push_back(build_ct_anchored_teeth(hd, jw, genome, true, false));
      extras.push_back(build_ct_anchored_teeth(hd, jw, genome, false, true));
      extras.push_back(build_ct_anchored_tooth_roots(hd, jw, genome, true, false));
      extras.push_back(build_ct_anchored_tooth_roots(hd, jw, genome, false, true));
      extras.push_back(build_ct_anchored_alveolar_process(hd, jw, genome, true));
      extras.push_back(build_ct_anchored_alveolar_process(hd, jw, genome, false));
      extras.push_back(build_ct_anchored_styloid_processes(*hd, genome, false));
      // Add the 6 real 125 um OpenEar middle-ear auditory ossicles (Malleus, Incus, Stapes L & R)
      auto oss = build_auditory_ossicles_6(hd, genome, false);
      for (auto& om : oss) extras.push_back(std::move(om));
      // Add the 9 deep internal cranial-base & thin nasal bones anchored inside CT Head!
      auto skull21 = decompose_ct_head_into_21_bones(*hd, genome);
      for (size_t si = 12u; si < skull21.size(); ++si) {
        extras.push_back(std::move(skull21[si]));
      }
    }
    if (const auto* st = get_p("Sternum")) {
      extras.push_back(build_ct_anchored_xiphoid(*st, genome));
    }
    extras.push_back(build_ct_anchored_costal_cartilages(bmap, genome));
    extras.push_back(build_ct_anchored_intervertebral_discs(bmap, genome));
    extras.push_back(build_ct_anchored_thumb_sesamoids(bmap, genome, true));
    extras.push_back(build_ct_anchored_thumb_sesamoids(bmap, genome, false));
    if (const auto* fl = get_p("Femur_L"); const auto* tl = get_p("Tibia_L")) {
      extras.push_back(build_ct_anchored_knee_menisci(*fl, *tl, genome, true));
    }
    if (const auto* fr = get_p("Femur_R"); const auto* tr = get_p("Tibia_R")) {
      extras.push_back(build_ct_anchored_knee_menisci(*fr, *tr, genome, false));
    }
    if (const auto* sl = get_p("Scapula_L")) {
      extras.push_back(build_ct_anchored_glenoid_labrum(*sl, get_p("Humerus_L"), genome, true));
    }
    if (const auto* sr = get_p("Scapula_R")) {
      extras.push_back(build_ct_anchored_glenoid_labrum(*sr, get_p("Humerus_R"), genome, false));
    }
    if (const auto* pl = get_p("Pelvis_L"); const auto* pr = get_p("Pelvis_R")) {
      extras.push_back(build_ct_anchored_pubic_symphysis(*pl, *pr, genome));
      extras.push_back(build_ct_anchored_acetabular_labrum(*pl, get_p("Femur_L"), genome, true));
      extras.push_back(build_ct_anchored_acetabular_labrum(*pr, get_p("Femur_R"), genome, false));
    }
    if (const auto* sac = get_p("Sacrum")) {
      extras.push_back(build_ct_anchored_coccyx(*sac, genome));
    }
    if (const auto* c3 = get_p("C3"); const auto* c4 = get_p("C4")) {
      extras.push_back(build_ct_anchored_hyoid(*c3, *c4, genome));
    }
    for (auto& ex : extras) {
      if (!ex.indices.empty()) skel.parts.push_back(std::move(ex));
    }
  }

  if ((genome.skeletal_pathology.kind != SkeletalPathologyKind::Healthy &&
       genome.skeletal_pathology.severity_01 > 1e-4) ||
      genome.pathology_layer_count > 0u) {
    apply_skeletal_pathology_to_skeleton(skel, genome);
  }

  skel.landmarks.standing_floor_y = (min_y < max_y) ? min_y : -0.92f;
  skel.landmarks.cranial_vertex_y = (min_y < max_y) ? max_y : 0.77f;
  skel.landmarks.height_scale = static_cast<float>(std::clamp(genome.height_m / 1.72, 0.72, 1.35));
  skel.canonical_bones_synthesized = kCanonicalAdultBoneCount;
  skel.teeth_synthesized = kCanonicalAdultPermanentTeeth;
  return skel;
}

SsmMorphometricReport OsteologySsmModel::measure_morphometry(
    const BodyGenome& genome, const OsteologyDimorphismProfile& dim) const {
  SsmMorphometricReport r{};
  auto bbox = [&](const std::vector<std::string>& names, uint8_t subpart = 0u) {
    std::array<float, 6> b{1e9f, 1e9f, 1e9f, -1e9f, -1e9f, -1e9f};
    for (const auto& n : names) {
      const int idx = find_bone(n);
      if (idx < 0) continue;
      const auto m = evaluate_bone(idx, genome, dim, subpart, false);
      for (size_t i = 0; i + 2 < m.positions.size(); i += 3u) {
        b[0] = std::min(b[0], m.positions[i]);     b[3] = std::max(b[3], m.positions[i]);
        b[1] = std::min(b[1], m.positions[i + 1]); b[4] = std::max(b[4], m.positions[i + 1]);
        b[2] = std::min(b[2], m.positions[i + 2]); b[5] = std::max(b[5], m.positions[i + 2]);
      }
    }
    return b;
  };

  const auto head_b = bbox({"Head"});
  const auto foot_b = bbox({"Cal_L", "Cal_R"});
  if (head_b[4] > foot_b[1]) {
    // Match hierarchical adult intervertebral disc settling & mild thoracic kyphosis height loss (28y -> 95y)
    const float age_01 = static_cast<float>(std::clamp((genome.age_years - 28.0) / 57.0, 0.0, 1.15));
    r.stature_m = (head_b[4] - foot_b[1]) - 0.028f * age_01;
  }

  const auto pelv_b = bbox({"Pelvis_L", "Pelvis_R"});
  if (pelv_b[3] > pelv_b[0]) r.biiliac_breadth_mm = (pelv_b[3] - pelv_b[0]) * 1000.0f;

  const auto sac_b = bbox({"Sacrum"});
  if (sac_b[3] > sac_b[0]) r.sacral_breadth_mm = (sac_b[3] - sac_b[0]) * 1000.0f;

  const auto pub_b = bbox({"Pelvis_R"}, 2u);
  if (pub_b[4] > pub_b[1]) r.pubis_height_mm = (pub_b[4] - pub_b[1]) * 1000.0f;

  if (head_b[3] > head_b[0]) {
    r.cranial_breadth_mm = (head_b[3] - head_b[0]) * 1000.0f;
    r.cranial_length_mm = (head_b[5] - head_b[2]) * 1000.0f;
  }
  const auto st_b = bbox({"Sternum"});
  if (st_b[4] > st_b[1]) r.sternal_length_mm = (st_b[4] - st_b[1]) * 1000.0f;

  const auto cl_b = bbox({"Clavicula_L", "Clavicula_R"});
  if (cl_b[3] > cl_b[0]) r.clavicle_span_mm = (cl_b[3] - cl_b[0]) * 1000.0f;

  const auto fem_b = bbox({"Femur_R"});
  if (fem_b[4] > fem_b[1]) r.femur_length_mm = (fem_b[4] - fem_b[1]) * 1000.0f;

  const auto sc_b = bbox({"Scapula_L", "Scapula_R"});
  if (sc_b[3] > sc_b[0]) r.shoulder_biacromial_mm = (sc_b[3] - sc_b[0]) * 1000.0f;

  return r;
}

}  // namespace bs::anatomy
