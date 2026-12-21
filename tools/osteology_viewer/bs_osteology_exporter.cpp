// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Compact Procedural Mesh Bundle Exporter for the Interactive 206-Bone Osteology Atlas Viewer.
 * Synthesizes origin-centered meshes for every BoneIsolationTarget (including isolated Os pubis,
 * Ilium, Ischium, Sacrum, C1 Atlas, C2 Axis, L4 Vertebra, Sternum, Thoracic Cage, Cranium+32 Teeth,
 * Mandible, Hyoid, Scapula, Clavicle, Humerus, Forearm, 27-Bone Hand, Femur, Patella, Lower Leg,
 * 26-Bone Foot, and Full 206-Bone Skeleton) for both Female 28y and Male 28y adults into a single
 * quantized binary bundle + JSON index consumed directly by `tools/osteology_viewer/index.html`.
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "anatomy/skeleton_mesh.h"

namespace fs_std = std::filesystem;

namespace {

struct TargetEntry {
  const char* key;
  bs::anatomy::BoneIsolationTarget target;
  float voxel_mm;
};

constexpr TargetEntry kTargets[] = {
    {"PubicBoneRight",   bs::anatomy::BoneIsolationTarget::PubicBoneRight,   1.8f},
    {"IliumRight",       bs::anatomy::BoneIsolationTarget::IliumRight,       3.0f},
    {"IschiumRight",     bs::anatomy::BoneIsolationTarget::IschiumRight,     2.4f},
    {"PelvisSacrum",     bs::anatomy::BoneIsolationTarget::PelvisSacrum,     3.8f},
    {"SacrumCoccyx",     bs::anatomy::BoneIsolationTarget::SacrumCoccyx,     2.6f},
    {"AtlasC1",          bs::anatomy::BoneIsolationTarget::AtlasC1,          1.6f},
    {"AxisC2",           bs::anatomy::BoneIsolationTarget::AxisC2,           1.6f},
    {"LumbarVertebraL4", bs::anatomy::BoneIsolationTarget::LumbarVertebraL4, 2.2f},
    {"Sternum",          bs::anatomy::BoneIsolationTarget::Sternum,          2.6f},
    {"ThoracicCage",     bs::anatomy::BoneIsolationTarget::ThoracicCage,     4.8f},
    {"CraniumMandible",  bs::anatomy::BoneIsolationTarget::CraniumMandible,  3.4f},
    {"Mandible",         bs::anatomy::BoneIsolationTarget::Mandible,         2.4f},
    {"Hyoid",            bs::anatomy::BoneIsolationTarget::Hyoid,            1.4f},
    {"ScapulaRight",     bs::anatomy::BoneIsolationTarget::ScapulaRight,     3.0f},
    {"ClavicleRight",    bs::anatomy::BoneIsolationTarget::ClavicleRight,    2.4f},
    {"HumerusRight",     bs::anatomy::BoneIsolationTarget::HumerusRight,     3.6f},
    {"ForearmRight",     bs::anatomy::BoneIsolationTarget::ForearmRight,     3.2f},
    {"HandRight27",      bs::anatomy::BoneIsolationTarget::HandRight27,      2.2f},
    {"FemurRight",       bs::anatomy::BoneIsolationTarget::FemurRight,       4.0f},
    {"PatellaRight",     bs::anatomy::BoneIsolationTarget::PatellaRight,     1.8f},
    {"LowerLegRight",    bs::anatomy::BoneIsolationTarget::LowerLegRight,    3.8f},
    {"FootRight26",      bs::anatomy::BoneIsolationTarget::FootRight26,      2.4f},
    {"FullSkeleton206",  bs::anatomy::BoneIsolationTarget::FullSkeleton206,  3.6f},
};

struct PackedMeshRecord {
  std::string sex;
  std::string key;
  uint64_t byte_offset = 0;
  uint32_t num_verts = 0;
  uint32_t num_indices = 0;
  float min_x = 0, min_y = 0, min_z = 0;
  float max_x = 0, max_y = 0, max_z = 0;
};

void append_skeleton_bin(
    const bs::anatomy::ProceduralSkeleton& skel, const std::string& sex, const std::string& key,
    std::vector<uint8_t>& bin, std::vector<PackedMeshRecord>& manifest) {
  // Compute combined bounding box for tight 16-bit normalized vertex quantization (14 bytes/vert!)
  float minx = 1e9f, miny = 1e9f, minz = 1e9f;
  float maxx = -1e9f, maxy = -1e9f, maxz = -1e9f;
  uint32_t total_v = 0, total_i = 0;
  for (const auto& part : skel.parts) {
    total_v += static_cast<uint32_t>(part.positions.size() / 3u);
    total_i += static_cast<uint32_t>(part.indices.size());
    for (size_t i = 0; i + 2 < part.positions.size(); i += 3u) {
      minx = std::min(minx, part.positions[i]);     maxx = std::max(maxx, part.positions[i]);
      miny = std::min(miny, part.positions[i + 1]); maxy = std::max(maxy, part.positions[i + 1]);
      minz = std::min(minz, part.positions[i + 2]); maxz = std::max(maxz, part.positions[i + 2]);
    }
  }
  if (total_v == 0 || total_i == 0) return;

  // Align to 4 bytes
  while ((bin.size() & 3u) != 0u) bin.push_back(0u);

  PackedMeshRecord rec{};
  rec.sex = sex;
  rec.key = key;
  rec.byte_offset = bin.size();
  rec.num_verts = total_v;
  rec.num_indices = total_i;
  rec.min_x = minx; rec.min_y = miny; rec.min_z = minz;
  rec.max_x = maxx; rec.max_y = maxy; rec.max_z = maxz;

  const float sx = std::max(1e-5f, maxx - minx);
  const float sy = std::max(1e-5f, maxy - miny);
  const float sz = std::max(1e-5f, maxz - minz);

  auto push_bytes = [&](const void* ptr, size_t n) {
    const auto* b = static_cast<const uint8_t*>(ptr);
    bin.insert(bin.end(), b, b + n);
  };

  // Layout per mesh chunk in binary file:
  //   1. uint16_t pos[3 * num_verts]   (quantized to [min, max])
  //   2. int8_t   norm[3 * num_verts]  (quantized [-127, 127])
  //   3. uint8_t  matId[num_verts]     (0=bone, 1=disc, 2=costal_cartilage, 3=dental_enamel)
  //   4. pad to 4 bytes
  //   5. uint32_t indices[num_indices]
  std::vector<uint16_t> qpos;
  std::vector<int8_t> qnorm;
  std::vector<uint8_t> qmat;
  std::vector<uint32_t> idxs;
  qpos.reserve(static_cast<size_t>(total_v) * 3u);
  qnorm.reserve(static_cast<size_t>(total_v) * 3u);
  qmat.reserve(total_v);
  idxs.reserve(total_i);

  uint32_t v_base = 0u;
  for (const auto& part : skel.parts) {
    const uint32_t nv = static_cast<uint32_t>(part.positions.size() / 3u);
    const uint8_t mid = static_cast<uint8_t>(part.material);
    for (uint32_t i = 0; i < nv; ++i) {
      const float px = (part.positions[i * 3u + 0u] - minx) / sx;
      const float py = (part.positions[i * 3u + 1u] - miny) / sy;
      const float pz = (part.positions[i * 3u + 2u] - minz) / sz;
      qpos.push_back(static_cast<uint16_t>(std::clamp(px * 65535.0f, 0.0f, 65535.0f)));
      qpos.push_back(static_cast<uint16_t>(std::clamp(py * 65535.0f, 0.0f, 65535.0f)));
      qpos.push_back(static_cast<uint16_t>(std::clamp(pz * 65535.0f, 0.0f, 65535.0f)));
      qnorm.push_back(static_cast<int8_t>(std::clamp(part.normals[i * 3u + 0u] * 127.0f, -127.0f, 127.0f)));
      qnorm.push_back(static_cast<int8_t>(std::clamp(part.normals[i * 3u + 1u] * 127.0f, -127.0f, 127.0f)));
      qnorm.push_back(static_cast<int8_t>(std::clamp(part.normals[i * 3u + 2u] * 127.0f, -127.0f, 127.0f)));
      qmat.push_back(mid);
    }
    for (uint32_t idx : part.indices) idxs.push_back(v_base + idx);
    v_base += nv;
  }

  push_bytes(qpos.data(), qpos.size() * sizeof(uint16_t));
  push_bytes(qnorm.data(), qnorm.size() * sizeof(int8_t));
  push_bytes(qmat.data(), qmat.size() * sizeof(uint8_t));
  while ((bin.size() & 3u) != 0u) bin.push_back(0u);
  push_bytes(idxs.data(), idxs.size() * sizeof(uint32_t));
  manifest.push_back(rec);
}

}  // namespace

int main(int argc, char** argv) {
  const fs_std::path out_dir = (argc >= 2) ? fs_std::path(argv[1]) : fs_std::path("tools/osteology_viewer/data");
  fs_std::create_directories(out_dir);

  bs::BodyGenome f28{};
  f28.age_years = 28.0; f28.height_m = 1.68; f28.sex = bs::BiologicalSex::Female;
  bs::BodyGenome m28{};
  m28.age_years = 28.0; m28.height_m = 1.80; m28.sex = bs::BiologicalSex::Male;

  std::vector<uint8_t> bin;
  bin.reserve(16u * 1024u * 1024u);
  std::vector<PackedMeshRecord> manifest;

  for (const auto& t : kTargets) {
    const auto sf = bs::anatomy::build_isolated_bone(f28, t.target, t.voxel_mm);
    append_skeleton_bin(sf, "female", t.key, bin, manifest);
    const auto sm = bs::anatomy::build_isolated_bone(m28, t.target, t.voxel_mm);
    append_skeleton_bin(sm, "male", t.key, bin, manifest);
    std::printf("[atlas_export] %-18s: F=%6zu tris | M=%6zu tris\n",
                t.key, sf.total_triangles(), sm.total_triangles());
  }

  {
    std::ofstream bf(out_dir / "osteology_meshes.bin", std::ios::binary | std::ios::trunc);
    bf.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
  }

  {
    std::ofstream jf(out_dir / "osteology_meshes_index.json", std::ios::trunc);
    jf << "{\n  \"binary_file\": \"osteology_meshes.bin\",\n  \"total_bytes\": " << bin.size() << ",\n  \"meshes\": [\n";
    for (size_t i = 0; i < manifest.size(); ++i) {
      const auto& r = manifest[i];
      jf << "    {\"sex\":\"" << r.sex << "\",\"key\":\"" << r.key
         << "\",\"byte_offset\":" << r.byte_offset
         << ",\"num_verts\":" << r.num_verts
         << ",\"num_indices\":" << r.num_indices
         << ",\"bmin\":[" << r.min_x << "," << r.min_y << "," << r.min_z << "]"
         << ",\"bmax\":[" << r.max_x << "," << r.max_y << "," << r.max_z << "]}"
         << (i + 1 < manifest.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
  }

  std::printf("[atlas_export] Wrote %zu meshes (%.2f MiB) to %s\n",
              manifest.size(), static_cast<double>(bin.size()) / (1024.0 * 1024.0), out_dir.c_str());
  return 0;
}
