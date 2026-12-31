// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Cerumen (Earwax) Physics, External Auditory Canal (EAC) Lining, Tympanic Membrane,
 * Middle-Ear Effusion & Inner-Ear Perilymph/Endolymph Vestibular Fluid Engine
 * (`bs_anatomy`, C++20/C++23, strictly adults 18-95y, universal FULL=1 & FULL=0).
 *
 * Grounded in peer-reviewed human otology, genetics, acoustics & vestibular fluid mechanics:
 *   - Gray's Anatomy (42nd Ed.): ~25 mm S-curved osteocartilaginous external auditory canal
 *     (lateral 1/3 cartilaginous cerumen-bearing skin, narrow isthmus, medial 2/3 bony skin),
 *     9.5 x 8.5 mm oval tympanic membrane tilted ~55 deg with concave umbo, pars tensa,
 *     pars flaccida (Shrapnell's membrane), and anteroinferior otoscopic cone-of-light.
 *   - Yoshiura et al. (2006, Nature Genetics): ABCC11 rs17822931 wet honey-amber lipid-rich
 *     vs dry pale-gray lamellar keratin cerumen spectrum (`cerumen_wet_01`).
 *   - Alberti (1964, J Laryngol Otol) & Litton (1963): outward tympanic-to-meatal epithelial
 *     conveyor-belt migration (~0.07 mm/day) vs medial impaction & oxidative darkening.
 *   - Chandler (1964) & Roeser/Ballachanda (1997): EAC patency & conductive hearing loss
 *     across 250..8000 Hz (0 dB clean, 4-10 dB partial, 15-40 dB >85% occluding plug).
 *   - Steinhausen (1931), Oman et al. (1987), Rabbitt (2019), Goldberg & Fernandez (1971):
 *     torsion-pendulum semicircular canal endolymph lag & cupula deflection dynamics
 *     (T1 ~ 5-7 s cupular elastic return, T2 ~ 0.005 s viscous fluid damping).
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "anatomy/skeleton_mesh.h"
#include "core/biofluid_catalog.h"
#include "core/body_params.h"
#include "core/human_genotype.h"

namespace bs::anatomy {

/// Anatomical ear side selector (Left = +X, Right = -X in Body Simulator cranial frame).
enum class EarSide : uint8_t {
  Left = 0u,
  Right = 1u,
};

inline constexpr size_t kCerumenCanalStations = 24u;
inline constexpr size_t kAudiometryBandCount = 6u;
inline constexpr std::array<float, kAudiometryBandCount> kAudiometryFreqHz = {
    250.0f, 500.0f, 1000.0f, 2000.0f, 4000.0f, 8000.0f,
};

/// Per-ear cerumen load, impaction, retention age, and middle-ear effusion parameters.
struct CerumenEarSideSpec {
  float cerumen_load_01 = 0.14f;             // [0..1] normal thin coating ~0.08-0.18, heavy ~0.80-1.00
  float impaction_01 = 0.0f;                 // [0..1] impaired clearance / medial swab impaction (>0.75 = plug)
  float retention_age_days = 10.0f;          // [0..365] days of wax retention (oxidative darkening & stiffening)
  float secretion_rate_scale = 1.0f;         // [0.1..3.0] ceruminous/sebaceous gland production multiplier
  float middle_ear_effusion_fill_01 = 0.0f;  // [0..1] serous otitis media fluid level in tympanic cavity
  float eustachian_pressure_dapa = 0.0f;     // [-350..+150] daPa middle-ear static pressure
};

/// Bilateral configuration for EAC cerumen, middle-ear effusion, and vestibular fluid mechanics.
struct CerumenEarFluidSpec {
  float cerumen_wet_01 = 0.88f;               // [0..1] ABCC11 rs17822931: 1 = wet amber, 0 = dry pale-gray flaky
  float canal_temperature_c = 37.0f;          // [30..41] C local EAC/tympanic temperature
  std::array<float, 3> gravity_dir{0.0f, -1.0f, 0.0f};  // World gravity unit direction (standing = 0, -1, 0)
  float vestibular_t1_s = 6.0f;               // [4.5..7.5] s Steinhausen cupular elastic return time constant
  float vestibular_t2_s = 0.005f;             // [0.003..0.007] s Steinhausen viscous fluid damping constant
  float vestibular_reid_tilt_deg = 0.0f;      // [0..30] deg optional horizontal canal tilt (0 = functional level)
  CerumenEarSideSpec left{};
  CerumenEarSideSpec right{};
};

/// Mesh synthesis & tessellation options for `attach_cerumen_and_inner_ear_to_skeleton`.
struct CerumenEarBuildOptions {
  bool include_eac_lining = true;
  bool include_tympanic_membrane = true;
  bool include_cerumen = true;
  bool include_middle_ear_effusion = true;
  bool include_inner_ear_perilymph = true;
  bool include_inner_ear_endolymph = true;
  int canal_axial_rings = 24;
  int canal_radial_segs = 18;
};

/// Evaluated ABCC11 cerumen rheology, thermal softening, adhesion, and oxidative optical properties.
struct CerumenMaterialReport {
  float cerumen_wet_01 = 0.88f;
  float oxidation_01 = 0.0f;
  float retention_age_days = 10.0f;
  float temperature_c = 37.0f;
  float zero_shear_viscosity_pa_s = 160.0f;   // mu_0 in Pa*s (wet: 80..650 Pa*s)
  float shear_viscosity_10s_pa_s = 40.0f;     // Shear-thinned viscosity at 10 s^-1
  float inf_shear_viscosity_pa_s = 14.0f;     // High-shear asymptotic viscosity
  float wall_adhesion_01 = 0.84f;             // [0..1] sticky canal-skin adhesion (high wet, low dry)
  float cohesion_01 = 0.82f;                  // [0..1] internal waxy cohesion (high wet, friable dry)
  float surface_roughness_01 = 0.20f;         // [0..1] glossy ~0.14-0.28 wet vs matte ~0.68-0.78 dry
  float glossiness_01 = 0.80f;                // 1 - surface_roughness_01
  float ior = 1.46f;
  std::array<float, 3> base_albedo_rgb{0.62f, 0.38f, 0.10f};  // Linear RGB
  float luminance_01 = 0.40f;                 // Rec.709 linear luminance (decreases with oxidation)
  float hounsfield_units = -35.0f;            // Lipid-rich wet (-45..-10) vs keratin dry (+15..+45)
  bool is_wet_phenotype = true;
  bool is_flaky_lamellar = false;
  bs::BioFluidMaterialProps biofluid_props{};
};

/// Axial 1D epithelial conveyor-belt migration and cerumen distribution state along one EAC.
struct CerumenMigrationState {
  EarSide side = EarSide::Left;
  float canal_length_mm = 25.0f;
  float cerumen_wet_01 = 0.88f;
  float impaction_01 = 0.0f;
  float secretion_rate_scale = 1.0f;
  float migration_velocity_mm_day = 0.07f;
  float elapsed_days = 0.0f;
  float total_shed_mg = 0.0f;
  std::array<float, kCerumenCanalStations> station_s{};         // 0 = medial TM, 1 = lateral meatus
  std::array<float, kCerumenCanalStations> canal_rx_mm{};       // Anteroposterior canal semi-axis (mm)
  std::array<float, kCerumenCanalStations> canal_ry_mm{};       // Superoinferior canal semi-axis (mm)
  std::array<float, kCerumenCanalStations> wax_mass_mg{};       // Cerumen mass per axial station (mg)
  std::array<float, kCerumenCanalStations> wax_age_days{};      // Local mean retention age (days)
  std::array<float, kCerumenCanalStations> wax_thickness_mm{};  // Effective radial coating thickness (mm)
  float total_wax_mass_mg = 0.0f;
  float weighted_mean_s = 0.72f;                                // Mass-weighted axial centroid [0..1]
  float weighted_mean_age_days = 10.0f;
  float max_occlusion_01 = 0.0f;
  bool has_impacted_plug = false;
};

/// External auditory canal patency and multi-band conductive hearing loss report (250..8000 Hz).
struct CanalAcousticsReport {
  float min_lumen_patency_01 = 1.0f;   // Minimum open cross-sectional area fraction [0..1]
  float mean_lumen_patency_01 = 1.0f;  // Axial mean open cross-sectional area fraction [0..1]
  float peak_occlusion_01 = 0.0f;      // 1 - min_lumen_patency_01
  float plug_length_mm = 0.0f;         // Axial length with >75% lumen occlusion
  float canal_resonance_hz = 3400.0f;  // Quarter-wave EAC acoustic resonance
  std::array<float, kAudiometryBandCount> freq_hz = kAudiometryFreqHz;
  std::array<float, kAudiometryBandCount> cerumen_loss_db{};
  std::array<float, kAudiometryBandCount> effusion_loss_db{};
  std::array<float, kAudiometryBandCount> total_conductive_loss_db{};
  float pta4_cerumen_loss_db = 0.0f;   // Pure-tone average (500, 1000, 2000, 4000 Hz)
  float pta4_total_loss_db = 0.0f;
  float max_conductive_loss_db = 0.0f;
};

/// Middle-ear tympanic cavity aeration and gravity-aligned serous effusion telemetry.
struct MiddleEarEffusionReport {
  bool present = false;
  float cavity_volume_ml = 0.65f;
  float fill_fraction_01 = 0.0f;
  float effusion_volume_ml = 0.0f;
  float air_volume_ml = 0.65f;
  float meniscus_height_mm = 0.0f;
  uint32_t air_microbubble_count = 0u;
  std::array<float, 3> cavity_center_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> fluid_centroid_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> effective_gravity_dir{0.0f, -1.0f, 0.0f};
  float eustachian_pressure_dapa = 0.0f;
  bs::BioFluidMaterialProps fluid_props{};
};

/// Exact Steinhausen torsion-pendulum semicircular canal endolymph and cupula state.
/// Channel indices: [0] = Horizontal (Lateral), [1] = Anterior (Superior), [2] = Posterior.
struct VestibularEndolymphState {
  EarSide side = EarSide::Left;
  float t1_cupula_s = 6.0f;
  float t2_viscous_s = 0.005f;
  float cupula_gain_deg_per_deg_s = 0.12f;
  float reid_tilt_deg = 0.0f;
  float elapsed_time_s = 0.0f;
  std::array<std::array<float, 3>, 3> canal_normals{};
  std::array<float, 3> prev_omega_rad_s{0.0f, 0.0f, 0.0f};
  std::array<double, 3> mode_z1{0.0, 0.0, 0.0};
  std::array<double, 3> mode_z2{0.0, 0.0, 0.0};
  std::array<float, 3> endolymph_displacement_rad{0.0f, 0.0f, 0.0f};
  std::array<float, 3> endolymph_velocity_rad_s{0.0f, 0.0f, 0.0f};
  std::array<float, 3> cupula_deflection_deg{0.0f, 0.0f, 0.0f};
  std::array<float, 3> sensed_angular_velocity_deg_s{0.0f, 0.0f, 0.0f};
  std::array<float, 3> afferent_firing_rate_hz{90.0f, 90.0f, 90.0f};
};

/// Inner-ear cochlear & vestibular perilymph and endolymph biophysical properties.
struct InnerEarFluidReport {
  float perilymph_volume_ml = 0.115f;
  float endolymph_volume_ml = 0.028f;
  float cochlear_turns = 2.5f;
  float endocochlear_potential_mv = 80.0f;
  bs::BioFluidMaterialProps perilymph_props{};
  bs::BioFluidMaterialProps endolymph_props{};
};

/// Per-ear geometric, acoustic, fluid, and mesh integrity audit summary.
struct EarSideAuditReport {
  EarSide side = EarSide::Left;
  float canal_length_mm = 0.0f;
  float isthmus_min_diameter_mm = 0.0f;
  float tm_major_mm = 0.0f;
  float tm_minor_mm = 0.0f;
  float tm_tilt_deg = 55.0f;
  float cone_of_light_alignment_01 = 0.0f;
  std::array<float, 3> meatus_center_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> tm_umbo_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> cone_of_light_normal{0.0f, 0.0f, 0.0f};
  CerumenMaterialReport cerumen_material{};
  CerumenMigrationState cerumen_state{};
  CanalAcousticsReport acoustics{};
  MiddleEarEffusionReport effusion{};
  InnerEarFluidReport inner_ear{};
  bool has_eac_mesh = false;
  bool has_tm_mesh = false;
  bool has_cerumen_mesh = false;
  bool has_effusion_mesh = false;
  bool has_perilymph_mesh = false;
  bool has_endolymph_mesh = false;
};

/// Combined bilateral audit telemetry across all emitted ear canal, cerumen & inner-ear meshes.
struct CerumenEarAuditReport {
  bool valid = false;
  float clamped_age_years = 23.0f;
  EarSideAuditReport left{};
  EarSideAuditReport right{};
  size_t total_layers_emitted = 0u;
  size_t total_vertices = 0u;
  size_t total_triangles = 0u;
  size_t total_non_finite_verts = 0u;
  size_t total_non_unit_normals = 0u;
  size_t total_invalid_indices = 0u;
  size_t non_positive_volume_meshes = 0u;
};

/// Derives ABCC11 rs17822931 cerumen wetness [0..1] from `HumanGenotype` (aligned with auricle_ear_system).
[[nodiscard]] float evaluate_abcc11_cerumen_wetness(const HumanGenotype& genotype) noexcept;

/// Builds a genetically calibrated bilateral `CerumenEarFluidSpec` for an adult (18-95y).
[[nodiscard]] CerumenEarFluidSpec make_cerumen_ear_spec_from_genotype(
    const BodyGenome& genome, const HumanGenotype& genotype) noexcept;

/// Evaluates ABCC11 wet vs dry cerumen rheology, thermal softening, adhesion, and oxidative color.
[[nodiscard]] CerumenMaterialReport evaluate_cerumen_material(
    float cerumen_wet_01,
    float retention_age_days,
    float temperature_c = 37.0f,
    float age_years = 23.0f) noexcept;

/// Initializes a 24-station axial EAC cerumen migration state from `spec` and adult `genome`.
[[nodiscard]] CerumenMigrationState init_cerumen_migration_state(
    EarSide side, const CerumenEarFluidSpec& spec, const BodyGenome& genome) noexcept;

/// Advances outward epithelial conveyor-belt migration (~0.07 mm/day), gland secretion,
/// shedding, oxidative aging, and medial impaction dynamics by `days` (>= 0).
void step_cerumen_migration(
    CerumenMigrationState& state, float days, float age_years = 23.0f) noexcept;

/// Computes exact lumen cross-sectional patency and 250..8000 Hz conductive hearing loss (dB).
[[nodiscard]] CanalAcousticsReport evaluate_canal_acoustics(
    const CerumenMigrationState& state, float middle_ear_effusion_fill_01 = 0.0f) noexcept;

/// Initializes exact Steinhausen semicircular canal endolymph state for one ear.
[[nodiscard]] VestibularEndolymphState init_vestibular_endolymph_state(
    EarSide side,
    float t1_cupula_s = 6.0f,
    float t2_viscous_s = 0.005f,
    float reid_tilt_deg = 0.0f) noexcept;

/// Integrates exact analytical Steinhausen endolymph inertial lag & cupula deflection across all
/// 3 orthogonal semicircular canals given head angular velocity `omega_rad_s` and acceleration
/// `alpha_rad_s2` over timestep `dt_s > 0`.
void step_vestibular_endolymph(
    VestibularEndolymphState& state,
    const std::array<float, 3>& omega_rad_s,
    const std::array<float, 3>& alpha_rad_s2,
    float dt_s) noexcept;

/// Evaluates inner-ear perilymph (IOR 1.334, ~0.00072 Pa*s) and endolymph biophysical properties.
[[nodiscard]] InnerEarFluidReport evaluate_inner_ear_biofluids(
    float temperature_c = 37.0f, float age_years = 23.0f) noexcept;

/// Synthesizes and attaches bilateral EAC lining, tympanic membrane, ABCC11 cerumen,
/// optional gravity-aligned middle-ear effusion, perilymph cochlea/vestibule, and endolymph
/// cochlear duct/utricle/saccule/semicircular canal meshes onto `skel`.
[[nodiscard]] CerumenEarAuditReport attach_cerumen_and_inner_ear_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const CerumenEarFluidSpec& spec = {},
    const CerumenEarBuildOptions& opt = {},
    const CerumenMigrationState* left_state_override = nullptr,
    const CerumenMigrationState* right_state_override = nullptr);

/// Audits finiteness, unit normals, valid triangle indices, and positive outward signed volume
/// across all `Ear_*` and ear `BioFluid_*` layers attached to `skel`.
[[nodiscard]] CerumenEarAuditReport audit_cerumen_and_inner_ear_meshes(
    const ProceduralSkeleton& skel);

/// Stateful bilateral coordinator combining cerumen migration, middle-ear effusion,
/// vestibular Steinhausen endolymph integration, acoustics, and 3D skeleton export.
class CerumenAndInnerEarFluidSystem {
 public:
  CerumenAndInnerEarFluidSystem() noexcept;
  explicit CerumenAndInnerEarFluidSystem(
      const BodyGenome& genome, const CerumenEarFluidSpec& spec = {}) noexcept;

  void configure(const BodyGenome& genome, const CerumenEarFluidSpec& spec = {}) noexcept;
  void set_gravity_dir(const std::array<float, 3>& gravity_dir) noexcept;
  void set_middle_ear_effusion(EarSide side, float fill_01) noexcept;

  void step_cerumen_migration(float days) noexcept;
  void step_vestibular_endolymph(
      const std::array<float, 3>& omega_rad_s,
      const std::array<float, 3>& alpha_rad_s2,
      float dt_s) noexcept;

  [[nodiscard]] CerumenMaterialReport evaluate_cerumen_material(EarSide side) const noexcept;
  [[nodiscard]] CanalAcousticsReport evaluate_canal_acoustics(EarSide side) const noexcept;
  [[nodiscard]] InnerEarFluidReport evaluate_inner_ear_biofluids() const noexcept;

  [[nodiscard]] CerumenEarAuditReport attach_to_skeleton(
      ProceduralSkeleton& skel, const CerumenEarBuildOptions& opt = {}) const;

  [[nodiscard]] const CerumenEarFluidSpec& spec() const noexcept { return spec_; }
  [[nodiscard]] const BodyGenome& genome() const noexcept { return genome_; }
  [[nodiscard]] const CerumenMigrationState& migration_state(EarSide side) const noexcept {
    return (side == EarSide::Left) ? left_cerumen_ : right_cerumen_;
  }
  [[nodiscard]] CerumenMigrationState& migration_state(EarSide side) noexcept {
    return (side == EarSide::Left) ? left_cerumen_ : right_cerumen_;
  }
  [[nodiscard]] const VestibularEndolymphState& vestibular_state(EarSide side) const noexcept {
    return (side == EarSide::Left) ? left_vestibular_ : right_vestibular_;
  }
  [[nodiscard]] VestibularEndolymphState& vestibular_state(EarSide side) noexcept {
    return (side == EarSide::Left) ? left_vestibular_ : right_vestibular_;
  }

 private:
  BodyGenome genome_{};
  CerumenEarFluidSpec spec_{};
  CerumenMigrationState left_cerumen_{};
  CerumenMigrationState right_cerumen_{};
  VestibularEndolymphState left_vestibular_{};
  VestibularEndolymphState right_vestibular_{};
};

}  // namespace bs::anatomy
