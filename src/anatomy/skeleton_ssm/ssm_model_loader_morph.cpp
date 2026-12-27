// SPDX-License-Identifier: AGPL-3.0-only
/**
 * `BSSM0001` CT statistical shape model disk loader, bone-record lookup, grid-LOD bone
 * decimation, forensic dimorphism defaults, and the per-bone CT morph pass
 * (`OsteologySsmModel::evaluate_bone`).
 */
#include "anatomy/skeleton_ssm.h"
#include "anatomy/skeleton_ssm/ssm_common.h"

namespace bs::anatomy {

using namespace ssm_detail;

// ---------------------------------------------------------------------------------------------
// BSSM0001 disk loader and bone-record lookup.
// ---------------------------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------------------------
// Grid-LOD decimation, forensic dimorphism defaults, and the per-bone CT morph pass.
// ---------------------------------------------------------------------------------------------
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

}  // namespace bs::anatomy
