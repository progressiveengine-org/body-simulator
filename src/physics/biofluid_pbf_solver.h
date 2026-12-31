// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Multi-Threaded Computational Biofluid Dynamics Solver (`bs_physics`, C++20).
 *
 * Implements a physically grounded, mass-conserving multi-species biological fluid engine:
 *   1. Non-Newtonian Carreau-Yasuda shear-thinning rheology (`BioFluidRheology`) with
 *      curated biological presets (aqueous/sweat/tears, plasma/serous, whole blood,
 *      low-mucin secretion, high-mucin saliva/mucus, thick chyme/hydrogel).
 *   2. Multi-threaded Position-Based Fluids (PBF / SPH) particle engine with deterministic
 *      flat spatial-hash counting sort, Poly6 density, Spiky pressure projection,
 *      Macklin-Muller tensile-instability correction, cohesive surface tension,
 *      aerodynamic drag, and shear-rate-dependent XSPH viscosity.
 *   3. Surface thin-film wetting and Nusselt lubrication rivulet solver on arbitrary
 *      3D triangle meshes with capillary pinning hysteresis and exact vertex-area volume
 *      conservation.
 *   4. Tate's-law capillary overhang pendant-drop detachment, free-fall dripping,
 *      secondary splash wetting, and de Gennes equilibrium floor puddles with radial
 *      spreading and coalescence.
 *   5. Viscoelastic polymer liquid bridges / filaments (spinnbarkeit) with multi-node
 *      catenary sag, Entov-Hinch elastocapillary waist necking, and Plateau-Rayleigh
 *      snap-off conserving total fluid volume.
 *   6. Bidirectional contact-probe fluid transfer between wet surfaces, puddles,
 *      departing probes, and secondary dry target surfaces.
 *   7. Parallel 3D triangle mesh extraction (`extract_fluid_geometry`) for droplets,
 *      meniscus floor puddles, necked viscoelastic filaments, and thick rivulet beads.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace bs::physics {

/// Built-in biological fluid rheology presets.
enum class BioFluidPreset : uint32_t {
  AqueousWater = 1u,          // Water, eccrine sweat, reflex tears
  PlasmaSerous = 2u,          // Blood plasma, lymph, serous transudate
  WholeBlood = 3u,            // Whole human blood (Cho-Kensey Carreau-Yasuda shear-thinning)
  LowMucinSecretion = 4u,     // Lubricious low-mucin serous-mucinous secretion
  HighMucinSalivaMucus = 5u,  // Viscoelastic mucin-rich saliva / nasal / airway mucus
  ThickChymeGel = 6u,         // Thick semi-fluid chyme / viscoelastic hydrogel
};

/// Multi-species non-Newtonian fluid material properties (SI units).
struct BioFluidRheology {
  uint32_t species_id = 1u;
  float rest_density_kg_m3 = 998.0f;         // Rest liquid density rho_0 (kg/m^3)
  float viscosity_zero_pa_s = 0.001f;        // Zero-shear dynamic viscosity mu_0 (Pa*s)
  float viscosity_inf_pa_s = 0.001f;         // Infinite-shear dynamic viscosity mu_inf (Pa*s)
  float carreau_lambda_s = 0.0f;             // Carreau-Yasuda relaxation time lambda (s)
  float carreau_power_n = 1.0f;              // Carreau-Yasuda power index n (1=Newtonian, <1 shear-thinning)
  float carreau_yasuda_a = 2.0f;             // Transition exponent a (2.0 = standard Carreau)
  float surface_tension_n_m = 0.072f;        // Air-liquid surface tension gamma (N/m)
  float extensional_relaxation_s = 0.0f;     // Elastocapillary relaxation tau_E (s); >0 enables filaments
  float max_filament_length_m = 0.0f;        // Maximum spinnbarkeit draw length L_max (m)
  float contact_angle_deg = 38.0f;           // Equilibrium wetting contact angle theta_c (deg)
  float evaporation_rate_m_s = 0.0f;         // Film thickness evaporation rate dh/dt (m/s)
  float porosity_absorption_rate = 0.0f;     // Substrate porosity absorption rate factor (1/s)
};

/// Returns a physically calibrated `BioFluidRheology` for one of the built-in presets.
[[nodiscard]] BioFluidRheology make_biofluid_rheology(BioFluidPreset preset) noexcept;

/// Convenience preset factory helpers for standalone integration.
[[nodiscard]] inline BioFluidRheology make_aqueous_rheology() noexcept {
  return make_biofluid_rheology(BioFluidPreset::AqueousWater);
}
[[nodiscard]] inline BioFluidRheology make_serous_rheology() noexcept {
  return make_biofluid_rheology(BioFluidPreset::PlasmaSerous);
}
[[nodiscard]] inline BioFluidRheology make_blood_rheology() noexcept {
  return make_biofluid_rheology(BioFluidPreset::WholeBlood);
}
[[nodiscard]] inline BioFluidRheology make_low_mucin_rheology() noexcept {
  return make_biofluid_rheology(BioFluidPreset::LowMucinSecretion);
}
[[nodiscard]] inline BioFluidRheology make_high_mucin_rheology() noexcept {
  return make_biofluid_rheology(BioFluidPreset::HighMucinSalivaMucus);
}
[[nodiscard]] inline BioFluidRheology make_thick_gel_rheology() noexcept {
  return make_biofluid_rheology(BioFluidPreset::ThickChymeGel);
}

/// Evaluates effective dynamic viscosity mu(shear_rate) under the Carreau-Yasuda model.
[[nodiscard]] float evaluate_carreau_yasuda_viscosity(
    const BioFluidRheology& rheology,
    float shear_rate_inv_s) noexcept;

/// Single PBF / SPH free fluid particle or falling droplet.
struct BioFluidParticle {
  std::array<float, 3> position{0.0f, 0.0f, 0.0f};
  std::array<float, 3> velocity{0.0f, 0.0f, 0.0f};
  float volume_m3 = 0.0f;
  float mass_kg = 0.0f;
  float radius_m = 0.0022f;
  float density_kg_m3 = 998.0f;
  float shear_rate_inv_s = 0.0f;
  float effective_viscosity_pa_s = 0.001f;
  float age_s = 0.0f;
  float detach_grace_s = 0.0f;
  int32_t last_detached_surface_id = -1;
  uint32_t species_id = 1u;
  bool active = true;
};

/// Anatomical landmark fluid emission source with exact fractional volume accumulation.
struct BioFluidEmitter {
  uint32_t emitter_id = 0u;
  std::array<float, 3> position{0.0f, 0.0f, 0.0f};
  std::array<float, 3> direction{0.0f, -1.0f, 0.0f};
  float radius_m = 0.0025f;
  float flow_rate_ml_s = 0.5f;         // Volumetric flow rate in mL/s (1 mL = 1e-6 m^3)
  float initial_speed_m_s = 0.06f;     // Ejection speed along `direction` (m/s)
  uint32_t species_id = 1u;
  bool active = true;
  float accumulated_volume_m3 = 0.0f;  // Fractional volume carried across substeps
  uint32_t spawn_counter = 0u;         // Deterministic golden-angle offset counter
};

/// Target triangle collision and thin-film wetting mesh (anatomical or environmental surface).
struct BioFluidSurfaceMesh {
  uint32_t surface_id = 0u;
  std::vector<std::array<float, 3>> positions;
  std::vector<std::array<float, 3>> normals;     // Optional; computed from triangles if empty
  std::vector<uint32_t> indices;                 // 3 * num_triangles
  std::vector<std::array<float, 3>> velocities;  // Optional per-vertex velocity (m/s)
  float wettability_01 = 0.75f;                  // [0..1] 0=hydrophobic, 1=superhydrophilic
  float porosity_01 = 0.0f;                      // [0..1] 0=impermeable, 1=porous absorbent
};

/// Per-surface thin-film wetness field attached to one `BioFluidSurfaceMesh`.
struct SurfaceWetnessField {
  uint32_t surface_id = 0u;
  std::vector<float> vertex_area_m2;                    // Dual barycentric area per vertex
  std::vector<float> volume_m3;                         // Conserved liquid volume per vertex (h_i * A_i)
  std::vector<float> thickness_m;                       // Film thickness h_i = V_i / A_i (m)
  std::vector<float> wetness_01;                        // Normalized optical wetness saturation [0..1]
  std::vector<uint32_t> species_id;                     // Dominant fluid species ID at vertex (0=dry)
  std::vector<std::array<float, 3>> rivulet_velocity;   // Tangential lubrication flow velocity (m/s)
  std::vector<float> detach_cooldown_s;                 // Overhang dripping cadence cooldown (s)

  [[nodiscard]] double total_volume_m3() const noexcept {
    double s = 0.0;
    for (float v : volume_m3) s += static_cast<double>(v > 0.0f ? v : 0.0f);
    return s;
  }
  [[nodiscard]] float max_thickness_m() const noexcept {
    float m = 0.0f;
    for (float h : thickness_m) if (h > m) m = h;
    return m;
  }
};

/// Persistent sessile liquid puddle resting on the floor plane.
struct FloorPuddle {
  uint32_t puddle_id = 0u;
  std::array<float, 3> center{0.0f, 0.0f, 0.0f};
  float volume_m3 = 0.0f;
  float radius_m = 0.004f;
  float height_m = 0.001f;
  uint32_t species_id = 1u;
  float age_s = 0.0f;
  bool active = true;
};

/// Anchor binding kind for viscoelastic filament endpoints.
enum class FilamentAnchorKind : uint8_t {
  WorldFixed = 0u,
  SurfaceVertex = 1u,
  ContactProbe = 2u,
};

/// Viscoelastic liquid bridge / polymer filament (spinnbarkeit) spanning two separating endpoints.
struct BioFluidFilament {
  uint32_t filament_id = 0u;
  uint32_t species_id = 1u;
  FilamentAnchorKind anchor_a_kind = FilamentAnchorKind::SurfaceVertex;
  uint32_t anchor_a_id = 0u;       // surface_id or probe_id
  uint32_t anchor_a_vertex = 0u;   // vertex index when anchor_a_kind == SurfaceVertex
  std::array<float, 3> anchor_a_pos{0.0f, 0.0f, 0.0f};

  FilamentAnchorKind anchor_b_kind = FilamentAnchorKind::ContactProbe;
  uint32_t anchor_b_id = 0u;       // surface_id or probe_id
  uint32_t anchor_b_vertex = 0u;   // vertex index when anchor_b_kind == SurfaceVertex
  std::array<float, 3> anchor_b_pos{0.0f, 0.0f, 0.0f};

  std::vector<std::array<float, 3>> nodes;            // Multi-node sagging centerline (endpoints pinned)
  std::vector<std::array<float, 3>> node_velocities;  // Per-node velocity for smooth inertial lag
  std::vector<float> node_radii_m;                    // Cross-section radius profile with waist necking

  float volume_m3 = 0.0f;
  float initial_length_m = 0.003f;
  float current_length_m = 0.003f;
  float initial_mid_radius_m = 0.001f;
  float mid_radius_m = 0.001f;
  float relaxation_s = 0.25f;
  float max_length_m = 0.10f;
  float age_s = 0.0f;
  bool active = true;
};

/// External contacting body (fingertip, hand, cloth patch, instrument, or opposing surface).
struct BioFluidContactProbe {
  uint32_t probe_id = 0u;
  std::array<float, 3> position{0.0f, 0.0f, 0.0f};
  std::array<float, 3> prev_position{0.0f, 0.0f, 0.0f};
  std::array<float, 3> velocity{0.0f, 0.0f, 0.0f};
  float radius_m = 0.008f;
  float wettability_01 = 0.75f;
  float carried_volume_m3 = 0.0f;
  uint32_t species_id = 0u;
  bool in_contact = false;
  bool active = true;

  // Separation tracking state for automatic viscoelastic filament spawning.
  int32_t last_contact_surface_id = -1;
  uint32_t last_contact_vertex = 0u;
  std::array<float, 3> last_contact_point{0.0f, 0.0f, 0.0f};
  uint32_t last_contact_species_id = 0u;
};

/// Element classification stored per vertex in `BioFluidRenderMesh`.
enum class BioFluidMeshElementKind : uint8_t {
  Droplet = 0u,
  FloorPuddle = 1u,
  Filament = 2u,
  RivuletBead = 3u,
};

/// Extracted 3D triangle mesh for droplets, floor puddles, filaments, and thick surface beads.
struct BioFluidRenderMesh {
  std::vector<std::array<float, 3>> positions;
  std::vector<std::array<float, 3>> normals;
  std::vector<std::array<float, 2>> uvs;
  std::vector<uint32_t> indices;               // 3 * num_triangles
  std::vector<uint32_t> vertex_species_id;
  std::vector<float> vertex_thickness_m;
  std::vector<uint8_t> vertex_element_kind;    // Castable to `BioFluidMeshElementKind`

  uint32_t droplet_meshes = 0u;
  uint32_t puddle_meshes = 0u;
  uint32_t filament_meshes = 0u;
  uint32_t rivulet_bead_meshes = 0u;
};

/// Global simulation parameters for `BioFluidSolver`.
struct BioFluidSolverConfig {
  std::array<float, 3> gravity_m_s2{0.0f, -9.81f, 0.0f};
  float particle_radius_m = 0.0022f;           // Default droplet radius (~2.2 mm, ~0.045 mL)
  float smoothing_radius_m = 0.00704f;         // SPH Poly6/Spiky support h (~3.2 * r_p)
  uint32_t pbf_iterations = 3u;                // PBF density constraint projection iterations
  float pbf_cfm_eps = 120.0f;                  // Constraint force mixing epsilon for stability
  float scorr_k = 0.001f;                      // Macklin-Muller tensile-instability correction k
  float scorr_dq_ratio = 0.25f;                // Delta-q / h ratio for s_corr
  float max_substep_dt_s = 0.005f;             // Maximum internal substep duration (s)
  float air_drag_coeff = 0.47f;                // Sphere drag coefficient C_d
  float floor_y_m = 0.0f;                      // Floor plane height (m)
  float floor_wettability_01 = 0.65f;          // Floor wettability [0..1]
  bool enable_floor = true;
  bool enable_overhang_dripping = true;
  bool enable_filaments = true;
  bool enable_evaporation = false;             // Off by default for strict short-time mass balance
  bool enable_absorption = false;              // Off by default unless porous cloth/substrate enabled
  float rivulet_bead_threshold_m = 0.00022f;   // Minimum film thickness to extract 3D bead geometry
  uint32_t filament_node_count = 11u;          // Nodes per viscoelastic filament centerline
  uint32_t max_particles = 32768u;
};

/// Exact mass/volume conservation and solver telemetry report.
struct BioFluidVolumeStats {
  double particles_volume_m3 = 0.0;
  double surface_films_volume_m3 = 0.0;
  double floor_puddles_volume_m3 = 0.0;
  double filaments_volume_m3 = 0.0;
  double probes_volume_m3 = 0.0;
  double evaporated_volume_m3 = 0.0;
  double absorbed_volume_m3 = 0.0;
  double total_active_volume_m3 = 0.0;
  double total_accounted_volume_m3 = 0.0;
  double total_injected_volume_m3 = 0.0;
  double conservation_error_m3 = 0.0;
  size_t active_particle_count = 0u;
  size_t active_puddle_count = 0u;
  size_t active_filament_count = 0u;
  uint64_t total_overhang_drops = 0u;
  uint64_t total_filaments_spawned = 0u;
  uint64_t total_filaments_snapped = 0u;
};

/// Complete multi-threaded biological fluid dynamics, thin-film, dripping, filament & contact solver.
class BioFluidSolver {
 public:
  explicit BioFluidSolver(const BioFluidSolverConfig& config = {});

  /// Sets worker thread count: 0 = automatic (`bs::default_num_threads`), 1 = deterministic serial,
  /// >1 = parallel execution via `bs::parallel_for_range`.
  void set_thread_count(uint32_t threads) noexcept { thread_count_ = threads; }
  [[nodiscard]] uint32_t thread_count() const noexcept { return thread_count_; }

  [[nodiscard]] const BioFluidSolverConfig& config() const noexcept { return config_; }
  void set_config(const BioFluidSolverConfig& config) noexcept { config_ = config; }

  /// Registers or updates a fluid species rheology table entry.
  void register_rheology(const BioFluidRheology& rheology);
  [[nodiscard]] const BioFluidRheology& get_rheology(uint32_t species_id) const noexcept;

  /// Clears all particles, film wetness, puddles, filaments, and conservation counters
  /// while preserving registered surfaces, emitters, probes, and rheologies.
  void reset_fluid_state();

  /// Registers a collision & thin-film target surface mesh (builds CSR adjacency and spatial hash).
  /// Returns the internal index in `surface_fields()`.
  size_t add_surface_mesh(BioFluidSurfaceMesh mesh);

  /// Updates vertex positions (and optionally normals/velocities) of an already-registered surface
  /// mesh and refreshes its spatial hash and triangle normals.
  bool update_surface_mesh_positions(
      uint32_t surface_id,
      const std::vector<std::array<float, 3>>& new_positions,
      float dt_s = 0.0f);

  /// Deposits a known liquid volume onto a surface mesh within `radius_m` of `center`
  /// (distributed smoothly by distance weight, conserving exact volume).
  bool deposit_surface_film(
      uint32_t surface_id,
      const std::array<float, 3>& center,
      float radius_m,
      float volume_m3,
      uint32_t species_id);

  /// Deposits a known liquid volume directly onto a single surface vertex.
  bool deposit_surface_vertex_volume(
      uint32_t surface_id,
      uint32_t vertex_idx,
      float volume_m3,
      uint32_t species_id);

  /// Adds an emitter and returns its `emitter_id`.
  uint32_t add_emitter(BioFluidEmitter emitter);
  bool set_emitter_active(uint32_t emitter_id, bool active) noexcept;
  bool set_emitter_pose(
      uint32_t emitter_id,
      const std::array<float, 3>& position,
      const std::array<float, 3>& direction) noexcept;

  /// Directly injects a single free PBF droplet particle and records its volume.
  size_t add_particle(
      const std::array<float, 3>& position,
      const std::array<float, 3>& velocity,
      float volume_m3,
      uint32_t species_id);

  /// Adds a bidirectional contact probe and returns its `probe_id`.
  uint32_t add_contact_probe(BioFluidContactProbe probe);
  bool set_contact_probe_pose(
      uint32_t probe_id,
      const std::array<float, 3>& position) noexcept;
  bool set_contact_probe_active(uint32_t probe_id, bool active) noexcept;
  [[nodiscard]] const BioFluidContactProbe* find_contact_probe(uint32_t probe_id) const noexcept;

  /// Manually spawns a viscoelastic liquid bridge between two surface vertices if fluid allows.
  uint32_t spawn_surface_filament(
      uint32_t surface_a_id,
      uint32_t vertex_a,
      uint32_t surface_b_id,
      uint32_t vertex_b,
      float volume_m3,
      uint32_t species_id);

  /// Advances the coupled fluid simulation by `dt_s` seconds (automatically substepped).
  void step(float dt_s);

  /// Extracts smooth, watertight, finite-normal 3D triangle geometry for all active fluid elements.
  [[nodiscard]] BioFluidRenderMesh extract_fluid_geometry() const;

  /// Computes exact volume conservation telemetry across every fluid compartment.
  [[nodiscard]] BioFluidVolumeStats compute_volume_stats() const noexcept;

  [[nodiscard]] const std::vector<BioFluidParticle>& particles() const noexcept { return particles_; }
  [[nodiscard]] const std::vector<BioFluidEmitter>& emitters() const noexcept { return emitters_; }
  [[nodiscard]] const std::vector<BioFluidSurfaceMesh>& surfaces() const noexcept { return surfaces_; }
  [[nodiscard]] const std::vector<SurfaceWetnessField>& surface_fields() const noexcept {
    return surface_fields_;
  }
  [[nodiscard]] const SurfaceWetnessField* find_surface_field(uint32_t surface_id) const noexcept;
  [[nodiscard]] const std::vector<FloorPuddle>& floor_puddles() const noexcept { return puddles_; }
  [[nodiscard]] const std::vector<BioFluidFilament>& filaments() const noexcept { return filaments_; }
  [[nodiscard]] const std::vector<BioFluidContactProbe>& contact_probes() const noexcept {
    return probes_;
  }
  [[nodiscard]] double simulation_time_s() const noexcept { return sim_time_s_; }

 private:
  struct SurfaceAccel {
    std::vector<uint32_t> adj_offsets;        // CSR vertex adjacency offsets (nv + 1)
    std::vector<uint32_t> adj_neighbors;      // Neighbor vertex indices
    std::vector<uint32_t> adj_rev_slot;       // Reverse edge slot index in `adj_neighbors`
    std::vector<float> adj_edge_len;          // Edge lengths L_ij (m)
    std::vector<float> adj_edge_width;        // Dual Voronoi cross-section width w_ij (m)

    // Flat counting-sort spatial hash over triangles for O(1) collision & probe queries.
    float tri_cell_size = 0.02f;
    uint32_t tri_table_size = 4096u;
    std::vector<uint32_t> tri_cell_start;
    std::vector<uint32_t> tri_cell_end;
    std::vector<uint32_t> tri_sorted_ids;
    std::vector<std::array<int32_t, 3>> tri_cell_coords;
    std::vector<uint32_t> large_tris;
    std::vector<std::array<float, 3>> tri_normals;
    std::array<float, 3> aabb_min{0.0f, 0.0f, 0.0f};
    std::array<float, 3> aabb_max{0.0f, 0.0f, 0.0f};
  };

  struct PairContactMemory {
    uint32_t surf_a_id = 0u;
    uint32_t surf_b_id = 0u;
    uint32_t vert_a = 0u;
    uint32_t vert_b = 0u;
    uint32_t species_id = 0u;
    bool in_contact = false;
  };

  void rebuild_surface_topology(size_t s_idx);
  void rebuild_surface_tri_grid(size_t s_idx);
  void substep(float dt);
  void step_emitters(float dt);
  void step_pbf_particles(float dt);
  void resolve_particle_collisions(float dt);
  void step_surface_films(float dt);
  void step_overhang_detachment(float dt);
  void step_floor_puddles(float dt);
  void step_contact_probes(float dt);
  void step_surface_pair_bridging();
  void step_filaments(float dt);

  void absorb_into_puddle(
      const std::array<float, 3>& pos,
      float volume_m3,
      uint32_t species_id);
  uint32_t create_filament_internal(
      FilamentAnchorKind kind_a,
      uint32_t id_a,
      uint32_t vert_a,
      const std::array<float, 3>& pos_a,
      FilamentAnchorKind kind_b,
      uint32_t id_b,
      uint32_t vert_b,
      const std::array<float, 3>& pos_b,
      float volume_m3,
      uint32_t species_id);
  void deposit_volume_to_anchor(
      FilamentAnchorKind kind,
      uint32_t id,
      uint32_t vertex_idx,
      const std::array<float, 3>& fallback_pos,
      float volume_m3,
      uint32_t species_id);
  std::array<float, 3> resolve_anchor_position(
      FilamentAnchorKind kind,
      uint32_t id,
      uint32_t vertex_idx,
      const std::array<float, 3>& fallback_pos) const noexcept;
  int32_t find_surface_index(uint32_t surface_id) const noexcept;
  int32_t find_probe_index(uint32_t probe_id) const noexcept;

  template <typename RangeFn>
  void run_parallel_range(size_t begin, size_t end, RangeFn&& fn, size_t min_chunk = 32u) const;

  BioFluidSolverConfig config_{};
  uint32_t thread_count_ = 0u;  // 0 = auto parallel, 1 = deterministic serial
  double sim_time_s_ = 0.0;

  std::vector<BioFluidRheology> rheologies_;
  BioFluidRheology fallback_rheology_{};

  std::vector<BioFluidParticle> particles_;
  std::vector<BioFluidEmitter> emitters_;
  std::vector<BioFluidSurfaceMesh> surfaces_;
  std::vector<SurfaceWetnessField> surface_fields_;
  std::vector<SurfaceAccel> surface_accels_;
  std::vector<FloorPuddle> puddles_;
  std::vector<BioFluidFilament> filaments_;
  std::vector<BioFluidContactProbe> probes_;
  std::vector<PairContactMemory> pair_contacts_;

  // Reusable PBF scratch buffers (avoid heap reallocations in hot loops).
  std::vector<std::array<float, 3>> pbf_pred_pos_;
  std::vector<std::array<float, 3>> pbf_delta_pos_;
  std::vector<std::array<float, 3>> pbf_new_vel_;
  std::vector<float> pbf_lambda_;
  std::vector<uint32_t> pbf_cell_hash_;
  std::vector<std::array<int32_t, 3>> pbf_cell_coord_;
  std::vector<uint32_t> pbf_cell_start_;
  std::vector<uint32_t> pbf_cell_end_;
  std::vector<uint32_t> pbf_sorted_idx_;
  std::vector<uint32_t> pbf_cell_counts_;

  uint32_t next_emitter_id_ = 1u;
  uint32_t next_probe_id_ = 1u;
  uint32_t next_puddle_id_ = 1u;
  uint32_t next_filament_id_ = 1u;

  double total_injected_volume_m3_ = 0.0;
  double total_evaporated_volume_m3_ = 0.0;
  double total_absorbed_volume_m3_ = 0.0;
  uint64_t total_overhang_drops_ = 0u;
  uint64_t total_filaments_spawned_ = 0u;
  uint64_t total_filaments_snapped_ = 0u;
};

}  // namespace bs::physics
