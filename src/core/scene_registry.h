// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include "core/body_params.h"

namespace bs {

/// Generational handle identifying an independent adult body in an unbounded multi-body scene.
struct BodyInstanceId {
  uint32_t index = 0;
  uint32_t generation = 0;

  [[nodiscard]] constexpr bool operator==(const BodyInstanceId&) const noexcept = default;
};

enum class SimulationLod : uint8_t {
  Lod0Hero = 0,       // Full 206-bone procedural skeleton, FEM soft tissue, Cosserat hair/chains, full FSI
  Lod1MidActive = 1,  // Articulated skeleton, muscle-activation proxies, wet/flushing shaders, guide hair
  Lod2Crowd = 2,      // GPU-instanced crowd body with live parameter hot-swap and muscle/sweat overlays
};

struct Vec3d {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
};

/// Unbounded Structure-of-Arrays (SoA) registry supporting 1 hero surgical body up to
/// dense animated crowds (e.g. dancers, athletes, astronauts) with live parameter
/// reconfiguration without stopping motion.
class SceneBodyRegistry {
 public:
  /// Global gravitational acceleration (m/s^2). Set {0, 0, 0} for microgravity (0-G).
  Vec3d gravity_mps2{0.0, -9.80665, 0.0};

  [[nodiscard]] std::optional<BodyInstanceId> spawn(BodyGenome genome, SimulationLod lod = SimulationLod::Lod0Hero) {
    genome.clothing = enforce_edition_clothing(genome.clothing);
    if (!validate_body_genome(genome).empty()) {
      return std::nullopt;
    }

    uint32_t idx = 0;
    if (!free_indices_.empty()) {
      idx = free_indices_.back();
      free_indices_.pop_back();
      alive_[idx] = 1;
      ++generations_[idx];
      genomes_[idx] = genome;
      lods_[idx] = lod;
      morph_revisions_[idx] = 1;
      positions_[idx] = Vec3d{};
    } else {
      idx = static_cast<uint32_t>(genomes_.size());
      alive_.push_back(1);
      generations_.push_back(1);
      genomes_.push_back(genome);
      lods_.push_back(lod);
      morph_revisions_.push_back(1);
      positions_.push_back(Vec3d{});
    }
    ++active_count_;
    return BodyInstanceId{.index = idx, .generation = generations_[idx]};
  }

  bool despawn(BodyInstanceId id) noexcept {
    if (!is_alive(id)) return false;
    alive_[id.index] = 0;
    ++generations_[id.index];
    free_indices_.push_back(id.index);
    --active_count_;
    return true;
  }

  /// Hot-swaps body parameters live during motion (increments morph_revision for async rebuild).
  bool reconfigure_live(BodyInstanceId id, BodyGenome updated) noexcept {
    if (!is_alive(id)) return false;
    updated.clothing = enforce_edition_clothing(updated.clothing);
    if (!validate_body_genome(updated).empty()) return false;
    genomes_[id.index] = updated;
    ++morph_revisions_[id.index];
    return true;
  }

  bool set_lod(BodyInstanceId id, SimulationLod lod) noexcept {
    if (!is_alive(id)) return false;
    lods_[id.index] = lod;
    return true;
  }

  [[nodiscard]] bool is_alive(BodyInstanceId id) const noexcept {
    return id.index < alive_.size() && alive_[id.index] == 1 && generations_[id.index] == id.generation;
  }

  [[nodiscard]] const BodyGenome* genome(BodyInstanceId id) const noexcept {
    return is_alive(id) ? &genomes_[id.index] : nullptr;
  }

  [[nodiscard]] uint64_t morph_revision(BodyInstanceId id) const noexcept {
    return is_alive(id) ? morph_revisions_[id.index] : 0;
  }

  [[nodiscard]] SimulationLod lod(BodyInstanceId id) const noexcept {
    return is_alive(id) ? lods_[id.index] : SimulationLod::Lod2Crowd;
  }

  [[nodiscard]] size_t active_count() const noexcept { return active_count_; }

  void set_microgravity() noexcept { gravity_mps2 = Vec3d{0.0, 0.0, 0.0}; }
  void set_earth_gravity() noexcept { gravity_mps2 = Vec3d{0.0, -9.80665, 0.0}; }

 private:
  std::vector<uint8_t> alive_;
  std::vector<uint32_t> generations_;
  std::vector<BodyGenome> genomes_;
  std::vector<SimulationLod> lods_;
  std::vector<uint64_t> morph_revisions_;
  std::vector<Vec3d> positions_;
  std::vector<uint32_t> free_indices_;
  size_t active_count_ = 0;
};

}  // namespace bs
