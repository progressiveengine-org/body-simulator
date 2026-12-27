// SPDX-License-Identifier: AGPL-3.0-only
/**
 * `BMYO0001` binary atlas serialization and build telemetry
 * (`bs_myology_builder`).
 */

#include "myology_builder_common.h"

namespace bs::myology_builder_detail {

void write_string(std::ofstream& out, const std::string& s) {
  const uint16_t len = static_cast<uint16_t>(std::min<size_t>(s.size(), 65535u));
  write_pod(out, len);
  if (len > 0u) out.write(s.data(), len);
}

/// Serializes `BMYO0001` (v3: octahedral fiber directions + cross-muscle AO)
/// and prints the build telemetry summary.
bool Builder::write_atlas() {
  // 6. Write compact BMYO0001 binary atlas (v3: includes per-vertex octahedral 3D fiber direction + cross-muscle AO!)
  std::filesystem::create_directories(out_path.parent_path());
  std::ofstream out(out_path, std::ios::binary);
  if (!out.is_open()) {
    std::fprintf(stderr, "[myology_builder] Failed to open output: %s\n", out_path.c_str());
    return false;
  }
  out.write("BMYO0001", 8);
  const uint32_t version = 3u;
  const uint32_t count = static_cast<uint32_t>(built.size());
  write_pod(out, version);
  write_pod(out, count);
  write_pod(out, 1.74f);
  write_pod(out, 1.78f);
  write_pod(out, 23.0f);
  write_pod(out, 85.0f);
  const std::string attrib =
      "BodyParts3D, (c) The Database Center for Life Science licensed under CC Attribution 4.0 International";
  write_string(out, attrib);

  for (const auto& s : built) {
    write_string(out, s.fj_id);
    write_string(out, s.fma_id);
    write_string(out, s.name);
    write_pod(out, s.region_id);
    write_pod(out, s.side);
    write_pod(out, s.is_aponeurosis);
    const uint8_t pad = 0u;
    write_pod(out, pad);

    write_pod(out, s.scale_male);
    write_pod(out, s.scale_age);
    write_pod(out, s.scale_bulge);
    write_pod(out, s.vol_cm3);
    write_pod(out, s.pcsa_cm2);
    write_pod(out, s.rest_len_mm);

    const uint32_t nv = static_cast<uint32_t>(s.pos_f.size() / 3u);
    const uint32_t nt = static_cast<uint32_t>(s.indices.size() / 3u);
    write_pod(out, nv);
    write_pod(out, nt);
    out.write(reinterpret_cast<const char*>(s.pos_f.data()), static_cast<std::streamsize>(s.pos_f.size() * sizeof(float)));
    out.write(reinterpret_cast<const char*>(s.d_male.data()), static_cast<std::streamsize>(s.d_male.size() * sizeof(int16_t)));
    out.write(reinterpret_cast<const char*>(s.d_age.data()), static_cast<std::streamsize>(s.d_age.size() * sizeof(int16_t)));
    out.write(reinterpret_cast<const char*>(s.d_bulge.data()), static_cast<std::streamsize>(s.d_bulge.size() * sizeof(int16_t)));
    out.write(reinterpret_cast<const char*>(s.mat_id.data()), static_cast<std::streamsize>(s.mat_id.size()));
    out.write(reinterpret_cast<const char*>(s.ao.data()), static_cast<std::streamsize>(s.ao.size()));
    out.write(reinterpret_cast<const char*>(s.joint_id.data()), static_cast<std::streamsize>(s.joint_id.size()));
    out.write(reinterpret_cast<const char*>(s.joint_id_b.data()), static_cast<std::streamsize>(s.joint_id_b.size()));
    out.write(reinterpret_cast<const char*>(s.joint_w_a.data()), static_cast<std::streamsize>(s.joint_w_a.size()));
    out.write(reinterpret_cast<const char*>(s.fiber_oct.data()), static_cast<std::streamsize>(s.fiber_oct.size()));
    out.write(reinterpret_cast<const char*>(s.indices.data()), static_cast<std::streamsize>(s.indices.size() * sizeof(uint32_t)));
  }
  out.close();

  const double size_mb = static_cast<double>(std::filesystem::file_size(out_path)) / (1024.0 * 1024.0);
  std::printf("[myology_builder] SUCCESS! Wrote %zu clinical MRI structures (skipped=%zu visceral/excl)\n",
              built.size(), skipped);
  std::printf("[myology_builder] Regions: HeadNeck=%zu, TrunkCore=%zu, UpperLimb=%zu, HipThigh=%zu, LowerLeg=%zu\n",
              region_counts[0], region_counts[1], region_counts[2], region_counts[3], region_counts[4]);
  std::printf("[myology_builder] Triangles: %zu raw -> %zu QEM-decimated | Atlas size: %.2f MiB -> %s\n",
              total_raw_tris, total_dec_tris, size_mb, out_path.c_str());
  return true;
}

}  // namespace bs::myology_builder_detail
