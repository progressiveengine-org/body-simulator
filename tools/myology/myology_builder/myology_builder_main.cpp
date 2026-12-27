// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Command line entry point and pipeline orchestration for the clinical
 * whole-body MRI myology atlas builder (`bs_myology_builder`).
 */

#include "myology_builder_common.h"

int main(int argc, char** argv) {
  bs::myology_builder_detail::Builder builder;
  return builder.run(argc, argv) ? 0 : 1;
}

namespace bs::myology_builder_detail {

/// Applies the command line overrides onto the pipeline state.
bool Builder::parse_args(int argc, char** argv) {
  bp_dir = "vault_staging/bodyparts3d/bp3d_4.0";
  ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  out_path = "vault_staging/bodyparts3d/bs_myology_atlas.bin";

  debug_tps = false;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    if (k == "--debug-tps") debug_tps = true;
    else if (k == "--bp3d-dir" && i + 1 < argc) bp_dir = argv[++i];
    else if (k == "--ssm" && i + 1 < argc) ssm_path = argv[++i];
    else if (k == "--out" && i + 1 < argc) out_path = argv[++i];
  }
  return true;
}

/// Runs the pipeline stages in order and reports success.
bool Builder::run(int argc, char** argv) {
  if (!parse_args(argc, argv)) return false;
  obj_dir = bp_dir / "isa_BP3D_4.0_obj_99";
  if (!std::filesystem::exists(obj_dir)) {
    std::fprintf(stderr, "[myology_builder] Missing BP3D OBJ dir: %s\n", obj_dir.c_str());
    return false;
  }

  if (!load_reference_skeletons()) return false;
  parse_bp3d_catalog();
  if (!fit_regional_tps()) return false;
  if (debug_tps) return true;
  collect_muscle_elements();
  build_all_structures();
  bake_cross_muscle_ao();
  return write_atlas();
}

}  // namespace bs::myology_builder_detail
