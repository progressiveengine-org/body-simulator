// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton_ssm.h"
#include "anatomy/skeleton_complementary.h"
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
  // Adult appendicular & long-bone lengths NEVER grow after epiphyseal closure (ages 18-95)!
  // Zero out spurious cadaver-cohort age-length regression on limbs/hands/feet; keep remodeling on axial/pelvis/cranium!
  const bool is_appendicular_fixed_length =
      starts_with(rec.name, "Femur_") || starts_with(rec.name, "Tibia_") || starts_with(rec.name, "Fibula_") ||
      starts_with(rec.name, "Patella_") || starts_with(rec.name, "Humerus_") || starts_with(rec.name, "Radius_") ||
      starts_with(rec.name, "Ulna_") || starts_with(rec.name, "Hand") || starts_with(rec.name, "Foot") ||
      starts_with(rec.name, "Cal_") || starts_with(rec.name, "Tal_") || starts_with(rec.name, "Nav_") ||
      starts_with(rec.name, "Cub_") || starts_with(rec.name, "MedCun_") || starts_with(rec.name, "InterCun_") ||
      starts_with(rec.name, "LatCun_") || starts_with(rec.name, "Clavicula_") || starts_with(rec.name, "Scapula_");
  const float w_age = is_appendicular_fixed_length ? 0.0f : (raw_w_age * 0.35f);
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

      // Pelvic inlet ovality (gynecoid widens transverse brim, android narrows anterior apex)
      if (uy > 0.35f && uy < 0.72f) {
        const float w_brim = std::exp(-((uy - 0.52f) * (uy - 0.52f)) / 0.025f);
        x += side_sign * gyn_delta * w_brim * (1.0f - 0.4f * lat);
      }
      if (tag == 1u) {
        // Iliac wing flare & greater sciatic notch posterior-inferior contour
        x *= (1.0f + flare_d * 0.65f * std::clamp((uy - 0.42f) / 0.58f, 0.0f, 1.0f));
        if (uz < 0.36f && uy < 0.64f) {
          const float w_sn = (1.0f - uz / 0.36f) * std::exp(-((uy - 0.48f) * (uy - 0.48f)) / 0.018f);
          y += sn_delta * w_sn;
          z -= sn_delta * 0.45f * w_sn;
        }
      } else if (tag == 2u) {
        // Klales/Phenice traits on Os pubis: ventral arc, subpubic concavity, medial ischiopubic ridge
        const float w_ramus = std::clamp(lat / 0.45f, 0.0f, 1.0f);
        y -= spc_delta * w_ramus;
        // Peer-reviewed subpubic angle dimorphism (PMID:24237808: Female 82.6+-7.7 deg vs Male 65.9+-7.2 deg)
        if (uy < 0.34f && lat > 0.14f && lat < 0.62f && uz > 0.48f) {
          const float w_sub = std::clamp((0.34f - uy) / 0.24f, 0.0f, 1.0f) *
                              std::clamp((lat - 0.14f) / 0.25f, 0.0f, 1.0f);
          // Male inferior pubic ramus descends more steeply & medially, narrowing the subpubic arch ~17 deg!
          x -= side_sign * (0.0085f * std::clamp(w_sex, 0.0f, 1.2f)) * w_sub;
          y -= (0.0070f * std::clamp(w_sex, 0.0f, 1.2f)) * w_sub;
        }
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
  } else if (is_rib && std::fabs(dim.ribcage_breadth_factor - 1.0f) > 1e-4f) {
    const float rb = dim.ribcage_breadth_factor;
    for (uint32_t i = 0; i < nv; ++i) pos[i * 3u + 0u] *= rb;
  } else if (is_shoulder && std::fabs(dim.shoulder_breadth_factor - 1.0f) > 1e-4f) {
    const float sb = dim.shoulder_breadth_factor;
    for (uint32_t i = 0; i < nv; ++i) pos[i * 3u + 0u] *= sb;
  }

  // Layer 3: Authentic Physiological Adult Skeletal Aging (ages 28 -> 95):
  //   - ZERO leg/arm length growth (guaranteed by w_age == 0 above!)
  //   - Progressive intervertebral disc height settling (~22 mm from L5 to Cranium by age 85)
  //   - Progressive mild thoracic kyphosis (+8.5 deg forward stoop above T12 by age 85)
  const float age_aging_01 = static_cast<float>(std::clamp((genome.age_years - 28.0) / 57.0, 0.0, 1.15));
  if (age_aging_01 > 1e-4f) {
    const bool is_lower_body =
        is_pelvis || rec.name == "Sacrum" ||
        starts_with(rec.name, "Femur_") || starts_with(rec.name, "Patella_") ||
        starts_with(rec.name, "Tibia_") || starts_with(rec.name, "Fibula_") ||
        starts_with(rec.name, "Cal_") || starts_with(rec.name, "Tal_") || starts_with(rec.name, "Nav_") ||
        starts_with(rec.name, "Cub_") || starts_with(rec.name, "MedCun_") || starts_with(rec.name, "InterCun_") ||
        starts_with(rec.name, "LatCun_") || starts_with(rec.name, "Foot");
    if (!is_lower_body) {
      // Smooth disc-compression drop proportional to height above L5/S1 (y ~ 0.05m -> Head y ~ 0.72m)
      // plus gentle thoracic kyphosis forward pitch around T10 pivot (y=0.25m, z=-0.04m)
      const float kyph_rad = age_aging_01 * (8.0f * 3.14159265f / 180.0f);
      const float ck = std::cos(kyph_rad), sk = std::sin(kyph_rad);
      const float piv_y = 0.24f, piv_z = -0.04f;
      // Compute bone mean Y so each rigid bone moves coherently as a rigid unit without internal distortion!
      float by = 0.0f;
      for (uint32_t i = 0; i < nv; ++i) by += pos[i * 3u + 1u];
      by /= static_cast<float>(std::max(nv, 1u));
      const float h_above_pelv = std::clamp((by - 0.04f) / 0.65f, 0.0f, 1.15f);
      const float disc_drop_y = -0.024f * age_aging_01 * h_above_pelv;
      const bool above_t10 = (by > piv_y) || starts_with(rec.name, "Humerus_") ||
                             starts_with(rec.name, "Radius_") || starts_with(rec.name, "Ulna_") ||
                             starts_with(rec.name, "Hand");
      const float kyph_w = above_t10 ? std::clamp((by - piv_y) / 0.25f, 0.25f, 1.0f) : 0.0f;
      const float k_ang = kyph_rad * kyph_w;
      const float cka = std::cos(k_ang), ska = std::sin(k_ang);
      (void)ck; (void)sk;
      for (uint32_t i = 0; i < nv; ++i) {
        float& y = pos[i * 3u + 1u];
        float& z = pos[i * 3u + 2u];
        y += disc_drop_y;
        if (k_ang > 1e-4f) {
          const float dy = y - piv_y;
          const float dz = z - piv_z;
          // Forward flexion (+Z forward, -Y slight droop)
          y = piv_y + dy * cka - dz * ska;
          z = piv_z + dy * ska + dz * cka;
        }
      }
    }
  }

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
  }
  return out;
}

namespace {

/// Calibrates standing adult tibiofemoral and patellofemoral joint spaces on both legs so
/// independent per-bone CT height/sex regression NEVER causes the femoral condyles to penetrate
/// into the tibial plateau (restores authentic ~4.8 mm healthy adult joint space thinning to ~3.5 mm
/// at age 85y and ~1.5 mm in OsteoarthritisHipKnee, while preserving exact Femur length & floor y=0!).
void calibrate_standing_knee_joints(ProceduralSkeleton& skel, const BodyGenome& genome) {
  auto find_part_mut = [&](const char* name) -> ProceduralBoneMesh* {
    for (auto& p : skel.parts) {
      if (p.name == name) return &p;
    }
    return nullptr;
  };
  auto is_below_knee_side = [](const std::string& n, const char* suf) {
    const size_t sl = std::char_traits<char>::length(suf);
    if (n.size() < sl || n.compare(n.size() - sl, sl, suf) != 0) return false;
    return starts_with(n, "Tibia_") || starts_with(n, "Fibula_") ||
           starts_with(n, "Cal_") || starts_with(n, "Tal_") || starts_with(n, "Nav_") ||
           starts_with(n, "Cub_") || starts_with(n, "MedCun_") || starts_with(n, "InterCun_") ||
           starts_with(n, "LatCun_") || starts_with(n, "Foot");
  };

  const float age_01 = static_cast<float>(std::clamp((genome.age_years - 25.0) / 65.0, 0.0, 1.0));
  const float oa_sev = (genome.skeletal_pathology.kind == SkeletalPathologyKind::OsteoarthritisHipKnee)
                           ? static_cast<float>(genome.skeletal_pathology.severity_01)
                           : 0.0f;
  // Physiological standing adult weight-bearing radiographic tibiofemoral joint space:
  // ~4.0 mm (23y) -> ~2.9 mm (85y) -> ~1.2 mm (OA), measured strictly over the flat bearing tibial plateau!
  const float target_tf_gap = std::max(0.0012f, (0.0040f - 0.0011f * age_01) * (1.0f - 0.65f * oa_sev));

  for (int side_i = 0; side_i < 2; ++side_i) {
    const char* suf = (side_i == 0) ? "_L" : "_R";
    auto* fem = find_part_mut(side_i == 0 ? "Femur_L" : "Femur_R");
    auto* tib = find_part_mut(side_i == 0 ? "Tibia_L" : "Tibia_R");
    auto* pat = find_part_mut(side_i == 0 ? "Patella_L" : "Patella_R");
    if (!fem || !tib || fem->positions.empty() || tib->positions.empty()) continue;

    // 1. Measure proximal tibial plateau bounds & distal femoral condyle nadir strictly over medial/lateral
    //    weight-bearing compartments (excluding the central tibial spines rising inside the intercondylar notch!)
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

    // Use 80th percentile of upward-facing tibial plateau vertices well outside central spines (0.22..0.42 tw)
    // so a single spine-shoulder peak NEVER artificially over-opens the joint space!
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
        std::sort(t_ys.begin(), t_ys.end());
        const float t_surf = t_ys[static_cast<size_t>(t_ys.size() * 80u / 100u)];
        min_condyle_gap = std::min(min_condyle_gap, f_c_min - t_surf);
      }
    }

    if (min_condyle_gap < 1e8f) {
      // Shift entire below-knee assembly (Tibia + Fibula + Foot) rigidly in Y so joint space == target_tf_gap!
      const float dy_tibia = std::clamp(min_condyle_gap - target_tf_gap, -0.015f, 0.008f);
      if (std::fabs(dy_tibia) > 0.0002f) {
        for (auto& p : skel.parts) {
          if (is_below_knee_side(p.name, suf)) {
            for (size_t i = 1; i < p.positions.size(); i += 3u) p.positions[i] += dy_tibia;
          }
        }
      }
    }

    // 2. Ensure Patella sits cleanly in front of the concave femoral trochlear sulcus (>= +1.8 mm clearance)
    //    at physiological adult Insall-Salvati height (inferior apex just above the open tibiofemoral joint line!)
    if (pat && !pat->positions.empty()) {
      float p_xmin = 1e9f, p_xmax = -1e9f, p_ymin = 1e9f, p_ymax = -1e9f, p_zmin = 1e9f;
      for (size_t i = 0; i + 2 < pat->positions.size(); i += 3u) {
        p_xmin = std::min(p_xmin, pat->positions[i]);      p_xmax = std::max(p_xmax, pat->positions[i]);
        p_ymin = std::min(p_ymin, pat->positions[i + 1u]); p_ymax = std::max(p_ymax, pat->positions[i + 1u]);
        p_zmin = std::min(p_zmin, pat->positions[i + 2u]);
      }
      const float p_cx = 0.5f * (p_xmin + p_xmax);
      const float p_cy = 0.5f * (p_ymin + p_ymax);
      // Sample the femoral trochlear sulcus directly behind the central patellar ridge!
      float f_troch_z = -1e9f;
      for (size_t i = 0; i + 2 < fem->positions.size(); i += 3u) {
        const float x = fem->positions[i], y = fem->positions[i + 1u], z = fem->positions[i + 2u];
        if (std::fabs(x - p_cx) < 0.008f && std::fabs(y - p_cy) < 0.012f) {
          f_troch_z = std::max(f_troch_z, z);
        }
      }
      if (f_troch_z > -1e8f) {
        const float target_pf_z = f_troch_z + 0.0018f;
        const float dz_pat = std::clamp(target_pf_z - p_zmin, 0.0f, 0.0055f);
        if (dz_pat > 0.0002f) {
          for (size_t i = 2; i < pat->positions.size(); i += 3u) pat->positions[i] += dz_pat;
        }
      }
    }
  }
}

/// Corrects the slight (~2.6 deg / +13.8 mm left-side-up) supine CT table pelvic roll present
/// in the raw clinical template so a standing adult has bilaterally level iliac crests, hips,
/// knees, and BOTH heels + forefeet planted dead flat on the standing floor plane!
void level_standing_lower_body(ProceduralSkeleton& skel) {
  auto find_part_mut = [&](const char* name) -> ProceduralBoneMesh* {
    for (auto& p : skel.parts) {
      if (p.name == name) return &p;
    }
    return nullptr;
  };
  auto is_foot_side = [](const std::string& n, const char* suf) {
    const size_t sl = std::char_traits<char>::length(suf);
    if (n.size() < sl || n.compare(n.size() - sl, sl, suf) != 0) return false;
    return starts_with(n, "Cal_") || starts_with(n, "Tal_") || starts_with(n, "Nav_") ||
           starts_with(n, "Cub_") || starts_with(n, "MedCun_") || starts_with(n, "InterCun_") ||
           starts_with(n, "LatCun_") || starts_with(n, "Foot");
  };
  auto is_leg_side = [&](const std::string& n, const char* suf) {
    const size_t sl = std::char_traits<char>::length(suf);
    if (n.size() < sl || n.compare(n.size() - sl, sl, suf) != 0) return false;
    return starts_with(n, "Femur_") || starts_with(n, "Patella_") ||
           starts_with(n, "Tibia_") || starts_with(n, "Fibula_") || is_foot_side(n, suf);
  };
  auto part_center_min = [](const ProceduralBoneMesh& p) {
    std::array<float, 6> r{1e9f, 1e9f, 1e9f, -1e9f, -1e9f, -1e9f};
    double sx = 0, sy = 0, sz = 0;
    const size_t nv = p.positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      const float x = p.positions[i * 3u], y = p.positions[i * 3u + 1u], z = p.positions[i * 3u + 2u];
      r[0] = std::min(r[0], x); r[3] = std::max(r[3], x);
      r[1] = std::min(r[1], y); r[4] = std::max(r[4], y);
      r[2] = std::min(r[2], z); r[5] = std::max(r[5], z);
      sx += x; sy += y; sz += z;
    }
    const float inv = (nv > 0u) ? (1.0f / static_cast<float>(nv)) : 1.0f;
    return std::tuple<float, float, float, std::array<float, 6>>{
        static_cast<float>(sx * inv), static_cast<float>(sy * inv), static_cast<float>(sz * inv), r};
  };

  auto* pl = find_part_mut("Pelvis_L");
  auto* pr = find_part_mut("Pelvis_R");
  if (!pl || !pr) return;

  const auto [lx, ly, lz, lb] = part_center_min(*pl);
  const auto [rx, ry, rz, rb] = part_center_min(*pr);
  (void)lz; (void)rz; (void)lb; (void)rb;
  const float dx_lr = lx - rx;
  if (std::fabs(dx_lr) < 0.05f) return;

  // Measure coronal roll from femoral heads (if full skeleton) or pelvic centers (if isolated PelvisSacrum)
  float roll_rad = 0.0f;
  const float piv_x = 0.5f * (lx + rx);
  const float piv_y = 0.5f * (ly + ry);
  if (auto* fl = find_part_mut("Femur_L"); auto* fr = find_part_mut("Femur_R")) {
    const auto [flx, fly, flz, flb] = part_center_min(*fl);
    const auto [frx, fry, frz, frb] = part_center_min(*fr);
    (void)flz; (void)frz;
    const float dy_h = flb[4] - frb[4];
    const float dx_h = std::max(std::fabs(flx - frx), 0.14f);
    roll_rad = std::clamp(-std::atan2(dy_h, dx_h), -0.070f, 0.070f);
    (void)fly; (void)fry;
  } else {
    roll_rad = std::clamp(-std::atan2(ly - ry, dx_lr), -0.070f, 0.070f);
  }

  // 1. Un-roll Pelvis_L, Pelvis_R & Sacrum rigidly around pelvic midpoint (keeps SI joints & hip sockets 100% intact!)
  const float cr = std::cos(roll_rad), sr = std::sin(roll_rad);
  auto rot_z_part = [&](ProceduralBoneMesh& p, float cx, float cy, float c_ang, float s_ang) {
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
  };
  rot_z_part(*pl, piv_x, piv_y, cr, sr);
  rot_z_part(*pr, piv_x, piv_y, cr, sr);
  if (auto* sac = find_part_mut("Sacrum")) {
    rot_z_part(*sac, piv_x, piv_y, cr, sr);
  }

  // 2. Translate each entire lower limb vertically to stay 100% seated inside its newly leveled acetabulum!
  //    (Vertical shift for hip socket at dx = +-0.095 m is +-dx * sin(roll_rad) -> keeps legs perfectly upright!)
  for (int side_i = 0; side_i < 2; ++side_i) {
    const char* suf = (side_i == 0) ? "_L" : "_R";
    const auto* fem = find_part_mut(side_i == 0 ? "Femur_L" : "Femur_R");
    if (!fem) continue;
    const auto [fx, fy, fz, fb] = part_center_min(*fem);
    (void)fy; (void)fz; (void)fb;
    const float dx_hip = fx - piv_x;
    const float dy_hip = dx_hip * sr;  // Exact vertical displacement of that side's acetabulum under rot_z!
    const float dx_shift = dx_hip * (cr - 1.0f);
    for (auto& p : skel.parts) {
      if (is_leg_side(p.name, suf)) {
        for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
          p.positions[i]      += dx_shift;
          p.positions[i + 1u] += dy_hip;
        }
      }
    }
  }

  // 3. Level each foot's sole (exact lowest Calcaneus heel vertex & lowest Forefoot/Sesamoid/Toe vertex)
  //    dead flat on the standing floor plane around the Talar ankle dome!
  std::array<float, 2> foot_min_y{1e9f, 1e9f};
  for (int side_i = 0; side_i < 2; ++side_i) {
    const char* suf = (side_i == 0) ? "_L" : "_R";
    const auto* cal = find_part_mut(side_i == 0 ? "Cal_L" : "Cal_R");
    const auto* tal = find_part_mut(side_i == 0 ? "Tal_L" : "Tal_R");
    if (!cal || !tal) continue;

    const auto [tcx, tcy, tcz, tb] = part_center_min(*tal);
    (void)tcx; (void)tb;

    // Exact lowest contact point on heel (Calcaneus)
    float heel_y = 1e9f, heel_z = tcz - 0.04f;
    for (size_t i = 0; i + 2 < cal->positions.size(); i += 3u) {
      if (cal->positions[i + 1u] < heel_y) {
        heel_y = cal->positions[i + 1u];
        heel_z = cal->positions[i + 2u];
      }
    }
    // Exact lowest contact point across forefoot (Metatarsals, Sesamoids, Phalanges)
    float fore_y = 1e9f, fore_z = tcz + 0.11f;
    for (const auto& p : skel.parts) {
      if (!is_foot_side(p.name, suf)) continue;
      if (starts_with(p.name, "Cal_") || starts_with(p.name, "Tal_")) continue;
      for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
        if (p.positions[i + 1u] < fore_y) {
          fore_y = p.positions[i + 1u];
          fore_z = p.positions[i + 2u];
        }
      }
    }
    if (fore_y > 1e8f) continue;

    const float dz_hf = std::max(fore_z - heel_z, 0.07f);
    // Exact sagittal ankle pitch around +X so heel contact & forefoot contact sit at identical Y!
    const float pitch_x = std::clamp(std::atan2(fore_y - heel_y, dz_hf), -0.22f, 0.22f);
    const float cp = std::cos(pitch_x), sp = std::sin(pitch_x);
    for (auto& p : skel.parts) {
      if (!is_foot_side(p.name, suf)) continue;
      for (size_t i = 0; i + 2 < p.positions.size(); i += 3u) {
        const float dy = p.positions[i + 1u] - tcy;
        const float dz = p.positions[i + 2u] - tcz;
        p.positions[i + 1u] = tcy + dy * cp - dz * sp;
        p.positions[i + 2u] = tcz + dy * sp + dz * cp;
        foot_min_y[side_i] = std::min(foot_min_y[side_i], p.positions[i + 1u]);
      }
      for (size_t i = 0; i + 2 < p.normals.size(); i += 3u) {
        const float ny = p.normals[i + 1u], nz = p.normals[i + 2u];
        p.normals[i + 1u] = ny * cp - nz * sp;
        p.normals[i + 2u] = ny * sp + nz * cp;
      }
    }
  }

  // 4. Eliminate any tiny residual < 6 mm bilateral sole height difference so BOTH feet touch y = 0.000 identically!
  if (foot_min_y[0] < 1e8f && foot_min_y[1] < 1e8f) {
    const float target_y = std::min(foot_min_y[0], foot_min_y[1]);
    for (int side_i = 0; side_i < 2; ++side_i) {
      const float rem = target_y - foot_min_y[side_i];
      if (std::fabs(rem) > 0.0002f && std::fabs(rem) < 0.012f) {
        const char* suf = (side_i == 0) ? "_L" : "_R";
        for (auto& p : skel.parts) {
          if (is_leg_side(p.name, suf)) {
            for (size_t i = 1; i < p.positions.size(); i += 3u) p.positions[i] += rem;
          }
        }
      }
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
      level_standing_lower_body(skel);
      const auto* pl = find_part("Pelvis_L");
      const auto* pr = find_part("Pelvis_R");
      const auto* sac = find_part("Sacrum");
      ProceduralBoneMesh sym = (pl && pr) ? build_ct_anchored_pubic_symphysis(*pl, *pr, genome) : ProceduralBoneMesh{};
      ProceduralBoneMesh coc = sac ? build_ct_anchored_coccyx(*sac, genome) : ProceduralBoneMesh{};
      if (!sym.indices.empty()) skel.parts.push_back(std::move(sym));
      if (!coc.indices.empty()) skel.parts.push_back(std::move(coc));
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
      const auto* hd = find_part("Head");
      const auto* jw = find_part("Jaw");
      auto upper_t = build_ct_anchored_teeth(hd, jw, genome, true, false);
      auto lower_t = build_ct_anchored_teeth(hd, jw, genome, false, true);
      auto upper_r = build_ct_anchored_tooth_roots(hd, jw, genome, true, false);
      auto lower_r = build_ct_anchored_tooth_roots(hd, jw, genome, false, true);
      ProceduralBoneMesh styloids = hd ? build_ct_anchored_styloid_processes(*hd, genome, false) : ProceduralBoneMesh{};
      std::vector<ProceduralBoneMesh> oss;
      if (hd) oss = build_auditory_ossicles_6(hd, genome, false);
      if (!upper_t.indices.empty()) skel.parts.push_back(std::move(upper_t));
      if (!lower_t.indices.empty()) skel.parts.push_back(std::move(lower_t));
      if (!upper_r.indices.empty()) skel.parts.push_back(std::move(upper_r));
      if (!lower_r.indices.empty()) skel.parts.push_back(std::move(lower_r));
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
      const auto bmap = build_map();
      auto cd = build_ct_anchored_intervertebral_discs(bmap, genome);
      if (!cd.indices.empty()) skel.parts.push_back(std::move(cd));
      append_cervical_micro_neurovascular(skel, genome);
      break;
    }
    case BoneIsolationTarget::ThoracicSpineT1T12: {
      for (int t = 1; t <= 12; ++t) add_named("T" + std::to_string(t));
      const auto bmap = build_map();
      auto td = build_ct_anchored_intervertebral_discs(bmap, genome);
      if (!td.indices.empty()) skel.parts.push_back(std::move(td));
      break;
    }
    case BoneIsolationTarget::Mandible: {
      add_named("Jaw");
      const auto* jw = find_part("Jaw");
      auto teeth = build_ct_anchored_teeth(nullptr, jw, genome, false, true);
      auto roots = build_ct_anchored_tooth_roots(nullptr, jw, genome, false, true);
      if (!teeth.indices.empty()) skel.parts.push_back(std::move(teeth));
      if (!roots.indices.empty()) skel.parts.push_back(std::move(roots));
      append_mandible_inferior_alveolar_canals(skel, genome);
      break;
    }
    case BoneIsolationTarget::MolarCariesSpecimen: {
      skel = build_molar_caries_specimen(genome);
      break;
    }
    case BoneIsolationTarget::ScapulaRight:     add_named("Scapula_R"); break;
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
      break;
    case BoneIsolationTarget::HandRight27: {
      add_prefix_suffix("Hand", "_R");
      const auto bmap = build_map();
      auto tses = build_ct_anchored_thumb_sesamoids(bmap, genome, false);
      if (!tses.indices.empty()) skel.parts.push_back(std::move(tses));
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
      calibrate_standing_knee_joints(skel, genome);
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
      genome.skeletal_pathology.kind != SkeletalPathologyKind::Healthy &&
      genome.skeletal_pathology.severity_01 > 1e-4) {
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
  // Calibrate physiological standing knee joint spaces & patellofemoral clearance BEFORE leveling feet!
  calibrate_standing_knee_joints(skel, genome);
  // Level raw supine CT coronal pelvic/left-leg roll & plant BOTH heels + forefeet flat on y=0!
  level_standing_lower_body(skel);
  min_y = 1e9f; max_y = -1e9f;
  for (const auto& p : skel.parts) {
    for (size_t v = 1; v < p.positions.size(); v += 3u) {
      min_y = std::min(min_y, p.positions[v]);
      max_y = std::max(max_y, p.positions[v]);
    }
  }
  if (include_complementary_soft_structures) {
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
    if (const auto* pl = get_p("Pelvis_L"); const auto* pr = get_p("Pelvis_R")) {
      extras.push_back(build_ct_anchored_pubic_symphysis(*pl, *pr, genome));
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

  if (genome.skeletal_pathology.kind != SkeletalPathologyKind::Healthy &&
      genome.skeletal_pathology.severity_01 > 1e-4) {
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
  if (head_b[4] > foot_b[1]) r.stature_m = head_b[4] - foot_b[1];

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
