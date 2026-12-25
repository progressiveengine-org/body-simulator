// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstdint>

#include "anatomy/skeleton_mesh.h"

namespace bs::anatomy {

/// Clinical true-pelvic coordinate frame extracted from live Pubic Symphysis & S4-S5 Sacral Hollow.
struct PelvicReproFrame {
  bool valid = false;
  float mid_x = 0.0f;
  float sym_top_y = -0.020f;
  float sym_bot_y = -0.062f;
  float sym_post_z = 0.045f;
  float sym_ant_z = 0.062f;
  float sac_hollow_z = -0.055f;
  float ischial_y = -0.016f;
  float mid_z = -0.005f;
};

/// Builds sub-millimeter adult Female Internal Reproductive Anatomy (18-95y, FULL edition only):
///   - High-res asymmetric piriform Uterus & protruding intravaginal Cervix (`Portio vaginalis`, 72x56)
///   - Complete full-length anatomical Vaginal Canal (75/88 mm) w/ Anterior & Deep Posterior Fornices,
///     Columnae Rugarum, 24 Transverse Rugae, Bartholin's & Skene's Glands
///   - 4-Layer Mid-Sagittal Histological Cutaway (Myometrium w/ cut Arcuate Vessels, 4.0 mm dark
///     Junctional Zone, cycle-day Endometrium, recessed Cavity Slit, Endocervical Arbor Vitae & Rugae)
///   - 4-Zone Fallopian Tubes (110 mm) w/ open plicated Abdominal Ostium, 22 Multi-Tiered Branched
///     Fimbriae + tethered 21 mm Fimbria Ovarica
///   - Sub-mm Follicular Ovaries (14 antral follicles, Graafian follicle / scalloped Corpus Luteum,
///     White Line of Farre-Waldeyer, + hemisected Ovarian Cutaway revealing Cortex/Medulla/Follicles)
///   - Silky translucent Broad Ligament (Mesometrium/Mesosalpinx/Mesovarium), Epoophoron tubules,
///     Cardinal/Round/Uterosacral folds & Corkscrew Uterine + Ovarian Pampiniform Vascular Pedicles
void build_female_reproductive_submm(
    ProceduralBoneMesh& out_mesh,
    const float cervix_base[3],
    const PelvicReproFrame& pf,
    float scale_lin,
    float ovary_scale_lin,
    float cycle_day,
    float age_u,
    bool sagittal_cutaway,
    uint8_t j_pelv);

/// Builds sub-millimeter adult Male Reproductive Anatomy (18-95y, FULL edition only):
///   - High-res McNeal/Myers sculpted Chestnut Prostate (56x68) w/ Posterior Median Sulcus,
///     anterior apical notch, Puboprostatic Ligaments, Denonvilliers' Fascia & Berry BPH (25y->85y)
///   - 4-Zone McNeal Mid-Sagittal Cutaway (AFMS, Nodular TZ w/ 85y BPH adenomas + dark Surgical
///     Capsule, dark conical CZ, PZ, 35-deg Prostatic Urethra, Verumontanum, Prostatic Utricle &
///     16 mm internal oblique Ejaculatory Duct)
///   - True 3D 9-Turn Hairpin Coiled-Tubule + 12-Diverticula Seminal Vesicles (w/ honeycomb cutaway)
///   - Tortuous Sacculated Ampullae + Full Pelvic-Inguinal-Scrotal Vas Deferens
///   - Capsule-hugging Neurovascular Bundles of Walsh, Santorini Dorsal Venous Complex, continuous
///     External Striated Rhabdosphincter & Multi-Lobular Cowper's Glands
///   - Bilateral Ovoid Testes (Left 7.5 mm lower), 3-Region Comma-Shaped Epididymides (Caput/Corpus/
///     Cauda + Appendix Testis), 8-Vein Braided Pampiniform Venous Plexus & Testicular Artery
///     (w/ hemisected Testicular Cutaway showing Tunica Albuginea, Mediastinum, Rete Testis,
///     14 Septula, Seminiferous Lobules & 10 Ductuli Efferentes!)
void build_male_reproductive_submm(
    ProceduralBoneMesh& out_mesh,
    const float prost_ctr[3],
    const PelvicReproFrame& pf,
    float bph_s,
    float h_scale,
    float age_u,
    bool sagittal_cutaway,
    uint8_t j_pelv);

}  // namespace bs::anatomy
