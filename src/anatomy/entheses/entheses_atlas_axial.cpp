// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Canonical TA2 enthesis atlas sections 1-6 (cranium/hyoid through pelvis).
 *
 * Verbatim slice of `src/anatomy/skeleton_entheses.cpp` (atlas fragment 1-6).
 */
#include "anatomy/entheses/entheses_common.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "anatomy/skeleton_entheses.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {

namespace entheses_detail {

/// Appends canonical atlas sections 1-6 (cranium, mandible, hyoid, vertebral
/// column, thoracic cage, shoulder girdle, arm/forearm and pelvis) to `b`.
void append_atlas_axial_sites(AtlasBuilder& b) {
  // =========================================================================
  // 1. CRANIUM, MANDIBLE & HYOID (~76 canonical TA2 sites)
  // =========================================================================
  // Midline cranial / mandibular / hyoid entheses (10)
  b.add_single("Head", "TA2:571", "Protuberantia occipitalis externa (Inion)", "External Occipital Protuberance",
               "Lig. nuchae; M. trapezius (pars descendens)", ER::CraniumMandible, EK::Ligament,
               EH::Fibrocartilaginous, EM::Tubercle, 0,
               0.50f, 0.28f, 0.04f, 0, -0.25f, -0.97f, 0, 0, 0, 10.0f, 8.0f, 0.65f, 0.72f, 180.0f, 420.0f);
  b.add_single("Head", "TA2:572", "Crista occipitalis externa", "External Occipital Crest",
               "Lig. nuchae (median fibrous septum)", ER::CraniumMandible, EK::Ligament,
               EH::FibrousPeriosteal, EM::Crest, 0,
               0.50f, 0.18f, 0.12f, 0, -0.45f, -0.89f, 0, 1.0f, -0.35f, 18.0f, 4.0f, 0.55f, 0.65f, 140.0f, 260.0f);
  b.add_single("Head", "TA2:556", "Tuberculum pharyngeum", "Pharyngeal Tubercle (Occipital Basilar)",
               "Raphe pharyngis; M. constrictor pharyngis superior; Lig. longitudinale anterius",
               ER::CraniumMandible, EK::AponeurosisFascia, EH::FibrousPeriosteal, EM::Tubercle, 0,
               0.50f, 0.14f, 0.44f, 0, -1.0f, 0.15f, 0, 0, 0, 5.5f, 5.0f, 0.40f, 0.50f, 45.0f, 85.0f);
  b.add_single("Head", "TA2:524", "Glabella", "Glabella (Frontal Nasal Root)",
               "M. procerus; M. corrugator supercilii", ER::CraniumMandible, EK::MuscleOrigin,
               EH::FibrousPeriosteal, EM::Tuberosity, 0,
               0.50f, 0.54f, 0.96f, 0, 0.10f, 0.99f, 0, 0, 0, 8.0f, 6.0f, 0.20f, 0.25f, 70.0f, 35.0f);
  b.add_single("Head", "TA2:762", "Spina nasalis anterior", "Anterior Nasal Spine",
               "M. depressor septi nasi; Cartilago septi nasi", ER::CraniumMandible, EK::MuscleOrigin,
               EH::FibrousPeriosteal, EM::EpicondyleProcess, 0,
               0.50f, 0.24f, 0.95f, 0, -0.25f, 0.97f, 0, 0, 0, 4.5f, 3.5f, 0.0f, 0.30f, 24.0f, 22.0f);
  b.add_single("Jaw", "TA2:843", "Protuberantia mentalis", "Mental Protuberance (Gnathion)",
               "M. mentalis; M. platysma (mental fibers)", ER::CraniumMandible, EK::MuscleOrigin,
               EH::FibrousPeriosteal, EM::Tuberosity, 0,
               0.50f, 0.12f, 0.96f, 0, -0.25f, 0.97f, 1.0f, 0, 0, 12.0f, 6.0f, 0.45f, 0.45f, 110.0f, 45.0f);
  b.add_single("HyoidBone", "TA2:871", "Corpus ossis hyoidei — Facies anterior", "Anterior Body of Hyoid",
               "M. mylohyoideus; M. geniohyoideus; M. sternohyoideus; M. omohyoideus",
               ER::CraniumMandible, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Crest, 0,
               0.50f, 0.55f, 0.92f, 0, 0.10f, 0.99f, 1.0f, 0, 0, 10.0f, 4.5f, 0.30f, 0.50f, 95.0f, 110.0f);
  b.add_single("HyoidBone", "TA2:871b", "Corpus ossis hyoidei — Margo inferior", "Inferior Margin of Hyoid",
               "M. sternohyoideus; M. omohyoideus; Membrana thyrohyoidea",
               ER::CraniumMandible, EK::Ligament, EH::FibrousPeriosteal, EM::Crest, 0,
               0.50f, 0.20f, 0.85f, 0, -0.95f, 0.30f, 1.0f, 0, 0, 10.0f, 3.5f, 0.20f, 0.40f, 70.0f, 80.0f);

  // Paired Cranial entheses on "Head" (18 x 2 = 36)
  b.add_mid_bilat("Head", "TA2:589", "Linea temporalis superior", "Superior Temporal Line",
                  "Fascia temporalis (lamina superficialis & profunda)", ER::CraniumMandible, EK::AponeurosisFascia,
                  EH::FibrousPeriosteal, EM::Line, 0.44f, 0.66f, 0.48f, 0.94f, 0.34f, 0.04f, 0.0f, 0.18f, 0.98f,
                  42.0f, 4.5f, 0.45f, 0.50f, 360.0f, 240.0f);
  b.add_mid_bilat("Head", "TA2:590", "Linea temporalis inferior", "Inferior Temporal Line",
                  "M. temporalis (broad fan-shaped origin across temporal fossa)", ER::CraniumMandible, EK::MuscleOrigin,
                  EH::FibrousPeriosteal, EM::Line, 0.46f, 0.55f, 0.48f, 0.98f, 0.18f, 0.04f, 0.0f, 0.12f, 0.99f,
                  38.0f, 5.0f, 0.40f, 0.55f, 580.0f, 540.0f);
  b.add_mid_bilat("Head", "TA2:573", "Linea nuchalis superior", "Superior Nuchal Line",
                  "M. trapezius; M. sternocleidomastoideus; M. splenius capitis; M. occipitalis",
                  ER::CraniumMandible, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Crest,
                  0.22f, 0.26f, 0.08f, 0.42f, -0.22f, -0.88f, 0.94f, -0.08f, 0.32f,
                  26.0f, 5.0f, 0.72f, 0.75f, 310.0f, 460.0f);
  b.add_mid_bilat("Head", "TA2:574", "Linea nuchalis inferior", "Inferior Nuchal Line",
                  "M. semispinalis capitis; M. rectus capitis posterior major & minor; M. obliquus capitis superior",
                  ER::CraniumMandible, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Line,
                  0.19f, 0.16f, 0.15f, 0.35f, -0.58f, -0.73f, 0.92f, -0.05f, 0.38f,
                  22.0f, 4.5f, 0.55f, 0.68f, 260.0f, 320.0f);
  b.add_mid_bilat("Head", "TA2:658", "Processus mastoideus — Apex & Facies lateralis", "Mastoid Process Enthesis",
                  "M. sternocleidomastoideus; M. splenius capitis; M. longissimus capitis",
                  ER::CraniumMandible, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::EpicondyleProcess,
                  0.40f, 0.15f, 0.32f, 0.84f, -0.36f, -0.40f, 0.15f, 0.90f, 0.40f,
                  14.0f, 8.5f, 0.65f, 0.78f, 240.0f, 380.0f);
  b.add_mid_bilat("Head", "TA2:659", "Incisura mastoidea", "Mastoid Notch (Digastric Groove)",
                  "M. digastricus (venter posterior)", ER::CraniumMandible, EK::MuscleOrigin,
                  EH::FibrousPeriosteal, EM::Sulcus, 0.34f, 0.13f, 0.33f, 0.25f, -0.94f, -0.22f, 0.18f, 0.10f, 0.98f,
                  11.0f, 4.0f, -0.55f, 0.50f, 85.0f, 110.0f);
  b.add_mid_bilat("Head", "TA2:786", "Arcus zygomaticus — Margo inferior", "Zygomatic Arch (Masseteric Origin)",
                  "M. masseter (pars superficialis & pars profunda)", ER::CraniumMandible, EK::MuscleOrigin,
                  EH::FibrousPeriosteal, EM::Crest, 0.47f, 0.28f, 0.64f, 0.72f, -0.68f, 0.10f, 0.18f, 0.08f, 0.98f,
                  22.0f, 4.5f, 0.45f, 0.68f, 220.0f, 680.0f);
  b.add_mid_bilat("Head", "TA2:790", "Os zygomaticum — Facies lateralis", "Zygomaticus Major & Minor Origin",
                  "M. zygomaticus major; M. zygomaticus minor; M. levator labii superioris",
                  ER::CraniumMandible, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Tuberosity,
                  0.38f, 0.30f, 0.84f, 0.62f, -0.10f, 0.78f, 0, 0, 0, 9.0f, 6.0f, 0.25f, 0.35f, 95.0f, 45.0f);
  b.add_mid_bilat("Head", "TA2:692", "Tuberculum articulare ossis temporalis", "Articular Tubercle (TMJ Capsule)",
                  "Lig. laterale temporomandibulare; Capsula articularis TMJ",
                  ER::CraniumMandible, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
                  0.44f, 0.24f, 0.48f, 0.65f, -0.75f, 0.12f, 0, 0, 0, 6.5f, 5.5f, 0.35f, 0.45f, 65.0f, 140.0f);
  b.add_mid_bilat("Head", "TA2:742", "Fossa canina maxillae", "Maxillary Canine Fossa",
                  "M. levator anguli oris", ER::CraniumMandible, EK::MuscleOrigin,
                  EH::FibrousPeriosteal, EM::Fossa, 0.21f, 0.25f, 0.89f, 0.32f, -0.05f, 0.94f, 0, 0, 0,
                  8.0f, 7.0f, -0.35f, 0.30f, 80.0f, 38.0f);
  b.add_mid_bilat("Head", "TA2:775", "Processus alveolaris maxillae — Crista buccinatoria", "Maxillary Buccinator Crest",
                  "M. buccinator (maxillary molar alveolar origin)", ER::CraniumMandible, EK::MuscleOrigin,
                  EH::FibrousPeriosteal, EM::Crest, 0.24f, 0.14f, 0.78f, 0.85f, -0.15f, 0.50f, 0.20f, 0.0, 0.98f,
                  14.0f, 4.0f, 0.30f, 0.45f, 110.0f, 85.0f);
  b.add_mid_bilat("Head", "TA2:528", "Margo supraorbitalis & Crista lacrimalis", "Medial Palpebral & Orbicularis Origin",
                  "Lig. palpebrale mediale; M. orbicularis oculi; M. corrugator supercilii",
                  ER::CraniumMandible, EK::Ligament, EH::FibrousPeriosteal, EM::Crest,
                  0.11f, 0.47f, 0.94f, 0.20f, 0.08f, 0.97f, 0, 0, 0, 7.0f, 4.5f, 0.0f, 0.30f, 45.0f, 30.0f);
  b.add_mid_bilat("Head", "TA2:625", "Lamina lateralis processus pterygoidei", "Lateral Pterygoid Plate",
                  "M. pterygoideus lateralis (caput inferius); M. pterygoideus medialis",
                  ER::CraniumMandible, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
                  0.17f, 0.14f, 0.56f, 0.82f, -0.25f, -0.50f, 0, 1.0f, 0, 12.0f, 5.0f, 0.0f, 0.65f, 180.0f, 340.0f);
  b.add_mid_bilat("Head", "TA2:626", "Hamulus pterygoideus & Lamina medialis", "Pterygoid Hamulus (TVP Pulley)",
                  "M. tensor veli palatini (tendon pulley); Raphe pterygomandibularis; M. constrictor pharyngis sup.",
                  ER::CraniumMandible, EK::TendonGroove, EH::OsteofibrousGroove, EM::Sulcus,
                  0.12f, 0.11f, 0.58f, -0.60f, -0.60f, -0.52f, 0, 1.0f, 0, 7.0f, 3.5f, 0.0f, 0.45f, 52.0f, 75.0f);
  b.add_mid_bilat("Head", "TA2:614", "Crista infratemporalis ossis sphenoidalis", "Infratemporal Crest (Greater Wing)",
                  "M. pterygoideus lateralis (caput superius); M. temporalis deep fibers",
                  ER::CraniumMandible, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
                  0.31f, 0.26f, 0.56f, 0.55f, -0.80f, 0.22f, 0.35f, 0.0, 0.93f, 14.0f, 4.5f, 0.0f, 0.55f, 130.0f, 210.0f);
  b.add_mid_bilat("StyloidProcesses_LR", "TA2:675", "Processus styloideus ossis temporalis", "Temporal Styloid Process (Riolan Bouquet)",
                  "M. styloglossus; M. stylohyoideus; M. stylopharyngeus; Lig. stylohyoideum; Lig. stylomandibulare",
                  ER::CraniumMandible, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::EpicondyleProcess,
                  0.45f, 0.35f, 0.50f, 0.20f, -0.85f, 0.48f, 0, 1.0f, -0.35f, 12.0f, 3.0f, 0.0f, 0.55f, 65.0f, 120.0f);
  b.add_mid_bilat("HyoidBone", "TA2:873", "Cornu majus ossis hyoidei", "Greater Horn of Hyoid",
                  "M. hyoglossus; M. constrictor pharyngis medius; M. thyrohyoideus; M. digastricus pulley",
                  ER::CraniumMandible, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::EpicondyleProcess,
                  0.38f, 0.60f, 0.32f, 0.72f, 0.35f, -0.60f, 0.35f, 0.25f, -0.90f, 12.0f, 3.5f, 0.0f, 0.45f, 75.0f, 95.0f);

  // Paired Mandibular entheses on "Jaw" (11 x 2 = 22)
  b.add_mid_bilat("Jaw", "TA2:863", "Processus coronoideus mandibulae", "Mandibular Coronoid Process",
                  "M. temporalis (tendon insertion — anterior, apex & medial temporal crest)",
                  ER::CraniumMandible, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::EpicondyleProcess,
                  0.42f, 0.88f, 0.46f, 0.20f, 0.75f, 0.62f, 0, 0.90f, 0.42f, 13.0f, 6.0f, 0.55f, 0.76f, 240.0f, 580.0f);
  b.add_mid_bilat("Jaw", "TA2:866", "Fovea pterygoidea mandibulae", "Pterygoid Fovea (Condylar Neck)",
                  "M. pterygoideus lateralis (inferior & superior heads + TMJ disc)",
                  ER::CraniumMandible, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Fossa,
                  0.45f, 0.84f, 0.16f, -0.42f, 0.15f, 0.89f, 0, 0, 0, 7.5f, 6.0f, -0.55f, 0.65f, 95.0f, 260.0f);
  b.add_mid_bilat("Jaw", "TA2:865", "Processus condylaris — Polus lateralis", "Lateral Condylar Pole (TMJ Ligament)",
                  "Lig. laterale temporomandibulare; Capsula articularis",
                  ER::CraniumMandible, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
                  0.49f, 0.93f, 0.10f, 0.96f, 0.20f, -0.18f, 0, 0, 0, 5.5f, 5.0f, 0.35f, 0.50f, 55.0f, 145.0f);
  b.add_mid_bilat("Jaw", "TA2:860", "Tuberositas masseterica", "Masseteric Tuberosity (Outer Angle)",
                  "M. masseter (superficial & deep bellies — powerful bite elevation)",
                  ER::CraniumMandible, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Tuberosity,
                  0.45f, 0.30f, 0.22f, 0.92f, -0.20f, -0.32f, 0.10f, 0.75f, 0.65f, 16.0f, 11.0f, 0.65f, 0.82f, 380.0f, 720.0f);
  b.add_mid_bilat("Jaw", "TA2:861", "Tuberositas pterygoidea", "Pterygoid Tuberosity (Inner Angle)",
                  "M. pterygoideus medialis; Lig. stylomandibulare (posterior angle)",
                  ER::CraniumMandible, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Tuberosity,
                  0.40f, 0.28f, 0.24f, -0.92f, -0.15f, -0.32f, 0.10f, 0.75f, 0.65f, 15.0f, 10.0f, 0.72f, 0.80f, 310.0f, 440.0f);
  b.add_mid_bilat("Jaw", "TA2:862", "Lingula mandibulae", "Mandibular Lingula",
                  "Lig. sphenomandibulare (medial mandibular pivot sling)",
                  ER::CraniumMandible, EK::Ligament, EH::FibrousPeriosteal, EM::EpicondyleProcess,
                  0.38f, 0.56f, 0.34f, -0.95f, 0.20f, -0.22f, 0, 0, 0, 6.0f, 4.5f, 0.45f, 0.55f, 42.0f, 95.0f);
  b.add_mid_bilat("Jaw", "TA2:850", "Linea mylohyoidea", "Mylohyoid Line (Inner Body)",
                  "M. mylohyoideus (oral diaphragm); M. constrictor pharyngis superior",
                  ER::CraniumMandible, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
                  0.28f, 0.26f, 0.62f, -0.86f, 0.45f, -0.22f, 0.55f, -0.28f, 0.78f, 26.0f, 4.0f, 0.65f, 0.62f, 190.0f, 140.0f);
  b.add_mid_bilat("Jaw", "TA2:847", "Linea obliqua mandibulae", "Mandibular External Oblique Line",
                  "M. buccinator; M. depressor anguli oris; M. depressor labii inferioris; M. platysma",
                  ER::CraniumMandible, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
                  0.36f, 0.30f, 0.62f, 0.88f, 0.20f, 0.42f, 0.45f, -0.35f, 0.82f, 24.0f, 4.5f, 0.55f, 0.58f, 175.0f, 120.0f);
  b.add_mid_bilat("Jaw", "TA2:849", "Fossa digastrica mandibulae", "Digastric Fossa (Inferior Chin)",
                  "M. digastricus (venter anterior)", ER::CraniumMandible, EK::MuscleInsertion,
                  EH::FibrousPeriosteal, EM::Fossa, 0.10f, 0.08f, 0.86f, -0.18f, -0.82f, -0.54f, 0, 0, 0,
                  8.0f, 5.5f, -0.55f, 0.62f, 88.0f, 105.0f);
  b.add_mid_bilat("Jaw", "TA2:848a", "Spina mentalis superior", "Superior Mental Spine (Genial Tubercle)",
                  "M. genioglossus (primary tongue protractor anchor)", ER::CraniumMandible, EK::MuscleOrigin,
                  EH::Fibrocartilaginous, EM::Tubercle, 0.04f, 0.22f, 0.84f, -0.12f, 0.15f, -0.98f, 0, 0, 0,
                  5.5f, 4.5f, 0.55f, 0.65f, 48.0f, 95.0f);
  b.add_mid_bilat("Jaw", "TA2:848b", "Spina mentalis inferior", "Inferior Mental Spine",
                  "M. geniohyoideus (hyoid elevator & tongue floor support)", ER::CraniumMandible, EK::MuscleOrigin,
                  EH::Fibrocartilaginous, EM::Tubercle, 0.04f, 0.14f, 0.85f, -0.12f, -0.22f, -0.96f, 0, 0, 0,
                  5.0f, 4.0f, 0.45f, 0.60f, 42.0f, 80.0f);

  // =========================================================================
  // 2. VERTEBRAL COLUMN: C1-C7, T1-T12, L1-L5, SACRUM & COCCYX (~155 sites)
  // =========================================================================
  // C1 Atlas (8)
  b.add_single("C1", "TA2:1049", "Tuberculum anterius atlantis", "Anterior Tubercle of Atlas",
               "Lig. longitudinale anterius; M. longus colli (superior oblique slip)",
               ER::CervicalSpine, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle, 0,
               0.50f, 0.50f, 0.96f, 0, 0, 1.0f, 0, 0, 0, 5.0f, 4.5f, 0.55f, 0.62f, 45.0f, 180.0f);
  b.add_single("C1", "TA2:1054", "Tuberculum posterius atlantis", "Posterior Tubercle of Atlas",
               "M. rectus capitis posterior minor; Lig. nuchae", ER::CervicalSpine, EK::MuscleOrigin,
               EH::FibrousPeriosteal, EM::Tubercle, 0,
               0.50f, 0.50f, 0.04f, 0, 0, -1.0f, 0, 0, 0, 5.5f, 4.5f, 0.55f, 0.60f, 48.0f, 130.0f);
  b.add_mid_bilat("C1", "TA2:1055", "Processus transversus atlantis", "Transverse Process of Atlas",
                  "M. obliquus capitis superior & inferior; M. rectus capitis lateralis; M. levator scapulae; M. splenius cervicis",
                  ER::CervicalSpine, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::EpicondyleProcess,
                  0.46f, 0.50f, 0.50f, 0.96f, 0, 0.25f, 0, 0, 0, 7.5f, 6.0f, 0.50f, 0.68f, 110.0f, 240.0f);
  b.add_mid_bilat("C1", "TA2:1046", "Tuberculum ligamenti transversi atlantis", "Transverse Ligament Tubercle",
                  "Lig. transversum atlantis (cruciate ligament — dens stabilizer)",
                  ER::CervicalSpine, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
                  0.14f, 0.50f, 0.58f, -0.96f, 0, -0.25f, 0, 0, 0, 4.5f, 4.5f, 0.35f, 0.55f, 38.0f, 360.0f);
  b.add_mid_bilat("C1", "TA2:1047", "Massa lateralis atlantis — Margo capsularis", "Atlanto-Occipital Capsule Rim",
                  "Capsula articularis atlantooccipitalis; Membrana atlantooccipitalis anterior/posterior",
                  ER::CervicalSpine, EK::JointCapsule, EH::Fibrocartilaginous, EM::Crest,
                  0.28f, 0.85f, 0.52f, 0.35f, 0.90f, 0.20f, 0, 0, 0, 7.0f, 5.0f, 0.0f, 0.40f, 85.0f, 220.0f);

  // C2 Axis (7)
  b.add_single("C2", "TA2:1059", "Apex dentis axis", "Apex of Dens (Alar & Apical Ligaments)",
               "Lig. apicis dentis; Ligg. alaria (bilateral occipito-odontoid check ligaments)",
               ER::CervicalSpine, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle, 0,
               0.50f, 0.96f, 0.72f, 0, 0.96f, 0.25f, 0, 0, 0, 4.5f, 4.5f, 0.35f, 0.55f, 44.0f, 310.0f);
  b.add_single("C2", "TA2:1063", "Processus spinosus axis (bifidus)", "Bifid Spinous Process of Axis",
               "M. obliquus capitis inferior; M. rectus capitis posterior major; M. semispinalis cervicis; M. spinalis cervicis; Lig. nuchae",
               ER::CervicalSpine, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::EpicondyleProcess, 0,
               0.50f, 0.26f, 0.06f, 0, -0.25f, -0.96f, 1.0f, 0, 0, 9.0f, 6.0f, 0.65f, 0.76f, 165.0f, 340.0f);
  b.add_mid_bilat("C2", "TA2:1062", "Processus transversus axis", "Transverse Process of Axis",
                  "M. levator scapulae; M. scalenus medius; M. splenius cervicis; M. intertransversarii",
                  ER::CervicalSpine, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::EpicondyleProcess,
                  0.45f, 0.42f, 0.48f, 0.92f, -0.25f, 0.28f, 0, 0, 0, 6.0f, 5.0f, 0.45f, 0.62f, 78.0f, 190.0f);
  b.add_mid_bilat("C2", "TA2:1061", "Lamina arcus axis — Ligamentum flavum bed", "C2 Lamina Flavum Bed",
                  "Lig. flavum (C2-C3); M. multifidus cervicis", ER::CervicalSpine, EK::Ligament,
                  EH::FibrousPeriosteal, EM::Crest, 0.18f, 0.24f, 0.26f, 0.25f, -0.60f, -0.75f, 0, 0, 0,
                  6.5f, 4.5f, 0.25f, 0.50f, 65.0f, 180.0f);
  b.add_single("C2", "TA2:1058", "Corpus axis — Crista anterior", "Anterior Body of Axis (ALL)",
               "Lig. longitudinale anterius; M. longus colli", ER::CervicalSpine, EK::Ligament,
               EH::FibrousPeriosteal, EM::Crest, 0,
               0.50f, 0.30f, 0.92f, 0, -0.15f, 0.98f, 0, 1.0f, 0, 7.0f, 5.5f, 0.30f, 0.45f, 82.0f, 220.0f);

  // C3..C7 (5 vertebrae x 5 sites = 25 sites)
  for (int v = 3; v <= 7; ++v) {
    const std::string bn = "C" + std::to_string(v);
    const std::string ta_base = "TA2:106" + std::to_string(v);
    const bool is_c7 = (v == 7);
    const char* sp_musc = is_c7
        ? "Lig. nuchae; M. trapezius; M. rhomboideus minor; M. serratus posterior superior; M. splenius capitis"
        : "Lig. nuchae; Lig. interspinale; M. semispinalis cervicis; M. multifidus; M. interspinales";
    b.add_single(bn, ta_base + "s",
                 is_c7 ? "Processus spinosus C7 (Vertebra prominens)" : ("Processus spinosus " + bn),
                 is_c7 ? "C7 Vertebra Prominens Spinous Process" : (bn + " Spinous Process"),
                 sp_musc, ER::CervicalSpine, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::EpicondyleProcess, 0,
                 0.50f, 0.32f, 0.05f, 0, -0.30f, -0.95f, 0, 0, 0,
                 is_c7 ? 8.0f : 6.0f, 5.5f, is_c7 ? 0.80f : 0.45f, 0.70f, is_c7 ? 145.0f : 82.0f, is_c7 ? 380.0f : 195.0f);
    b.add_mid_bilat(bn.c_str(), (ta_base + "a").c_str(),
                    (v == 6 ? "Tuberculum caroticum (Chassaignac) C6" : ("Tuberculum anterius processus transversi " + bn)).c_str(),
                    (v == 6 ? "C6 Carotid Tubercle (Chassaignac)" : (bn + " Anterior Transverse Tubercle")).c_str(),
                    "M. scalenus anterior; M. longus capitis; M. longus colli",
                    ER::CervicalSpine, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Tubercle,
                    0.36f, 0.45f, 0.66f, 0.72f, -0.15f, 0.68f, 0, 0, 0, 5.5f, 4.5f, (v == 6 ? 0.65f : 0.40f), 0.58f, 58.0f, 155.0f);
    b.add_mid_bilat(bn.c_str(), (ta_base + "p").c_str(),
                    ("Tuberculum posterius processus transversi " + bn).c_str(),
                    (bn + " Posterior Transverse Tubercle").c_str(),
                    is_c7 ? "M. scalenus medius & posterior; M. iliocostalis cervicis; M. longissimus cervicis"
                          : "M. scalenus medius; M. levator scapulae; M. splenius cervicis; M. longissimus",
                    ER::CervicalSpine, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Tubercle,
                    0.44f, 0.42f, 0.48f, 0.88f, -0.20f, -0.42f, 0, 0, 0, 6.0f, 4.5f, 0.45f, 0.60f, 68.0f, 185.0f);
  }

  // T1..T12 (12 vertebrae x 5 sites = 60 sites)
  for (int v = 1; v <= 12; ++v) {
    const std::string bn = "T" + std::to_string(v);
    const std::string ta_base = "TA2:108" + std::to_string(v);
    const char* sp_musc = (v <= 5)
        ? "M. trapezius; M. rhomboideus major; M. splenius; Lig. supraspinale & interspinale; M. spinalis"
        : ((v <= 10)
               ? "M. trapezius (pars ascendens); M. latissimus dorsi; M. multifidus; Lig. supraspinale"
               : "M. latissimus dorsi; M. serratus posterior inferior; Fascia thoracolumbalis; Lig. supraspinale");
    b.add_single(bn, ta_base + "s", "Processus spinosus " + bn, bn + " Spinous Process", sp_musc,
                 ER::ThoracicSpine, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::EpicondyleProcess, 0,
                 0.50f, 0.24f, 0.04f, 0, -0.42f, -0.90f, 0, 0.55f, -0.83f, 8.0f, 5.5f, 0.55f, 0.72f, 118.0f, 320.0f);
    b.add_mid_bilat(bn.c_str(), (ta_base + "t").c_str(),
                    ("Processus transversus " + bn).c_str(), (bn + " Transverse Process").c_str(),
                    (v <= 10) ? "Lig. costotransversarium laterale & superius; M. levatores costarum; M. longissimus thoracis; M. rotatores"
                              : "M. longissimus thoracis; M. multifidus; M. intertransversarii; Fascia thoracolumbalis",
                    ER::ThoracicSpine, EK::Ligament, EH::Fibrocartilaginous, EM::EpicondyleProcess,
                    0.45f, 0.62f, 0.34f, 0.85f, 0.12f, -0.50f, 0, 0, 0, 7.0f, 5.5f, 0.50f, 0.68f, 98.0f, 280.0f);
    b.add_single(bn, ta_base + "b", "Corpus vertebrae " + bn + " — Facies anterior", bn + " Anterior Body (ALL)",
                 (v == 12) ? "Lig. longitudinale anterius; Crus dextrum/sinistrum diaphragmatis; M. psoas major"
                           : "Lig. longitudinale anterius; Lig. capitis costae radiatum",
                 ER::ThoracicSpine, EK::Ligament, EH::FibrousPeriosteal, EM::Line, 0,
                 0.50f, 0.52f, 0.96f, 0, 0, 1.0f, 1.0f, 0, 0, 11.0f, 5.5f, 0.25f, 0.42f, 140.0f, 410.0f);
    b.add_single(bn, ta_base + "l", "Lamina arcus " + bn + " — Crista ligamenti flavi", bn + " Ligamentum Flavum Crest",
                 "Lig. flavum (elastic interlaminar stabilizer)", ER::ThoracicSpine, EK::Ligament,
                 EH::FibrousPeriosteal, EM::Crest, 0,
                 0.50f, 0.38f, 0.30f, 0, -0.45f, 0.88f, 1.0f, 0, 0, 9.0f, 4.0f, 0.25f, 0.50f, 95.0f, 290.0f);
  }

  // L1..L5 (5 vertebrae x 8 sites = 40 sites)
  for (int v = 1; v <= 5; ++v) {
    const std::string bn = "L" + std::to_string(v);
    const std::string ta_base = "TA2:110" + std::to_string(v);
    const bool is_l5 = (v == 5);
    b.add_single(bn, ta_base + "s", "Processus spinosus " + bn, bn + " Spinous Process",
                 "Fascia thoracolumbalis (lamina posterior); M. latissimus dorsi; M. multifidus; Lig. supraspinale & interspinale",
                 ER::LumbarSpine, EK::AponeurosisFascia, EH::Fibrocartilaginous, EM::EpicondyleProcess, 0,
                 0.50f, 0.38f, 0.04f, 0, -0.10f, -0.99f, 0, 1.0f, 0, 10.0f, 6.0f, 0.65f, 0.78f, 185.0f, 540.0f);
    b.add_mid_bilat(bn.c_str(), (ta_base + "c").c_str(),
                    ("Processus costalis (transversus) " + bn).c_str(), (bn + " Costal Transverse Process").c_str(),
                    is_l5 ? "Lig. iliolumbale (massive pelvic tether); M. psoas major; M. quadratus lumborum; Fascia thoracolumbalis"
                          : "M. psoas major; M. quadratus lumborum; M. transversus abdominis (middle thoracolumbar fascia)",
                    ER::LumbarSpine, is_l5 ? EK::Ligament : EK::MuscleOrigin, EH::FibrousPeriosteal, EM::EpicondyleProcess,
                    0.46f, 0.54f, 0.42f, 0.94f, 0.05f, 0.32f, 1.0f, 0, 0, 9.0f, 5.5f, 0.60f, 0.74f, 155.0f, is_l5 ? 820.0f : 440.0f);
    b.add_mid_bilat(bn.c_str(), (ta_base + "m").c_str(),
                    ("Processus mamillaris " + bn).c_str(), (bn + " Mammillary Process").c_str(),
                    "M. multifidus lumborum (deep segmental stabilizers); M. intertransversarii mediales",
                    ER::LumbarSpine, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::Tubercle,
                    0.22f, 0.78f, 0.36f, 0.50f, 0.35f, -0.78f, 0, 0, 0, 5.5f, 4.5f, 0.65f, 0.68f, 62.0f, 260.0f);
    b.add_mid_bilat(bn.c_str(), (ta_base + "a").c_str(),
                    ("Processus accessorius " + bn).c_str(), (bn + " Accessory Process").c_str(),
                    "M. longissimus thoracis (pars lumborum); M. intertransversarii mediales",
                    ER::LumbarSpine, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Tubercle,
                    0.32f, 0.50f, 0.36f, 0.45f, -0.25f, -0.85f, 0, 0, 0, 4.5f, 4.0f, 0.50f, 0.64f, 45.0f, 210.0f);
    b.add_single(bn, ta_base + "b", "Corpus vertebrae " + bn + " — Facies anterior", bn + " Anterior Body (ALL & Crura)",
                 (v <= 3) ? "Lig. longitudinale anterius; Crus dextrum/sinistrum diaphragmatis; M. psoas major"
                          : "Lig. longitudinale anterius; M. psoas major",
                 ER::LumbarSpine, EK::Ligament, EH::FibrousPeriosteal, EM::Line, 0,
                 0.50f, 0.50f, 0.96f, 0, 0, 1.0f, 1.0f, 0, 0, 14.0f, 6.5f, 0.25f, 0.45f, 210.0f, 680.0f);
  }

  // Sacrum & Coccyx (15 sites)
  b.add_single("Sacrum", "TA2:1126", "Crista sacralis mediana", "Median Sacral Crest",
               "Aponeurosis m. erectoris spinae; M. multifidus; Lig. supraspinale",
               ER::SacrumCoccyx, EK::AponeurosisFascia, EH::FibrousPeriosteal, EM::Crest, 0,
               0.50f, 0.56f, 0.14f, 0, 0.25f, -0.96f, 0, 0.95f, 0.30f, 36.0f, 7.0f, 0.95f, 0.80f, 420.0f, 960.0f);
  b.add_single("Sacrum", "TA2:1118", "Promontorium ossis sacri", "Sacral Promontory (ALL)",
               "Lig. longitudinale anterius (lumbosacral anterior tether)", ER::SacrumCoccyx, EK::Ligament,
               EH::Fibrocartilaginous, EM::Crest, 0,
               0.50f, 0.92f, 0.88f, 0, 0.35f, 0.93f, 1.0f, 0, 0, 18.0f, 6.5f, 0.35f, 0.45f, 210.0f, 780.0f);
  b.add_mid_bilat("Sacrum", "TA2:1132", "Tuberositas ossis sacri", "Sacral Tuberosity (Interosseous SI Lig)",
                  "Ligg. sacroiliaca interossea & posteriora (primary weight-transfer load sling!)",
                  ER::SacrumCoccyx, EK::Ligament, EH::Fibrocartilaginous, EM::Tuberosity,
                  0.30f, 0.72f, 0.30f, 0.62f, 0.20f, -0.76f, 0.25f, 0.92f, 0.28f, 22.0f, 11.0f, 1.15f, 0.92f, 620.0f, 2400.0f);
  b.add_mid_bilat("Sacrum", "TA2:1129", "Crista sacralis lateralis & Margo lateralis", "Lateral Sacral Crest",
                  "Lig. sacrotuberosum; Lig. sacrospinosum; M. gluteus maximus; M. erector spinae",
                  ER::SacrumCoccyx, EK::Ligament, EH::FibrousPeriosteal, EM::Crest,
                  0.34f, 0.44f, 0.22f, 0.60f, 0.15f, -0.78f, 0.35f, 0.92f, 0.18f, 26.0f, 8.0f, 0.85f, 0.82f, 440.0f, 1450.0f);
  b.add_mid_bilat("Sacrum", "TA2:1120", "Facies pelvica sacri (S2-S4)", "Anterior Sacral Piriformis Origin",
                  "M. piriformis (pelvic S2-S4 lateral mass origin)", ER::SacrumCoccyx, EK::MuscleOrigin,
                  EH::FibrousPeriosteal, EM::Fossa, 0.24f, 0.46f, 0.62f, -0.20f, -0.25f, 0.94f, 0, 0.92f, 0.38f,
                  22.0f, 11.0f, -0.35f, 0.48f, 380.0f, 420.0f);
  b.add_mid_bilat("Sacrum", "TA2:1131", "Ala ossis sacri — Margo anterior", "Sacral Ala (Iliolumbar & Ant SI Lig)",
                  "Lig. sacroiliacum anterius; Lig. iliolumbale (lumbosacral band); M. iliacus slip",
                  ER::SacrumCoccyx, EK::Ligament, EH::FibrousPeriosteal, EM::Crest,
                  0.36f, 0.84f, 0.72f, 0.30f, 0.55f, 0.78f, 0.85f, -0.20f, -0.45f, 18.0f, 7.0f, 0.35f, 0.52f, 240.0f, 850.0f);
  b.add_mid_bilat("Sacrum", "TA2:1127", "Crista sacralis intermedia", "Intermediate Sacral Crest (Multifidus)",
                  "M. multifidus (deep sacral lamina origin); Lig. sacroiliacum posterius longum",
                  ER::SacrumCoccyx, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
                  0.16f, 0.54f, 0.18f, 0.25f, 0.20f, -0.94f, 0, 0.95f, 0.30f, 28.0f, 5.5f, 0.60f, 0.70f, 260.0f, 520.0f);
  b.add_single("CoccyxCo1ToCo4", "TA2:1143", "Apex & Margo ossis coccygis", "Coccygeal Pelvic Floor Anchor",
               "M. levator ani (iliococcygeus & pubococcygeus); M. coccygeus; M. sphincter ani externus; Lig. anococcygeum; M. gluteus maximus",
               ER::SacrumCoccyx, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::EpicondyleProcess, 0,
               0.50f, 0.35f, 0.48f, 0, -0.55f, -0.82f, 0, 1.0f, 0, 10.0f, 6.0f, 0.0f, 0.55f, 130.0f, 185.0f);
  b.add_mid_bilat("CoccyxCo1ToCo4", "TA2:1144", "Cornu coccygeum & Margo lateralis", "Lateral Coccygeal Margin",
                  "Lig. sacrospinosum; Lig. sacrotuberosum; M. coccygeus",
                  ER::SacrumCoccyx, EK::Ligament, EH::FibrousPeriosteal, EM::Crest,
                  0.38f, 0.68f, 0.45f, 0.88f, 0.15f, -0.45f, 0, 1.0f, 0, 7.0f, 3.5f, 0.0f, 0.48f, 68.0f, 145.0f);

  // =========================================================================
  // 3. THORACIC CAGE: STERNUM, XIPHOID & RIBS 1-12 (~88 sites)
  // =========================================================================
  b.add_single("Sternum", "TA2:1170", "Incisura jugularis sterni", "Jugular Notch (Interclavicular Lig)",
               "Lig. interclaviculare; Fascia cervicalis profunda", ER::ThoracicCage, EK::Ligament,
               EH::Fibrocartilaginous, EM::Sulcus, 0,
               0.50f, 0.96f, 0.45f, 0, 0.98f, 0.15f, 1.0f, 0, 0, 10.0f, 5.0f, 0.0f, 0.45f, 95.0f, 260.0f);
  b.add_mid_bilat("Sternum", "TA2:1171", "Manubrium sterni — Origo m. sternocleidomastoidei", "SCM Sternal Head Origin",
                  "M. sternocleidomastoideus (caput sternale); Lig. sternoclaviculare anterius",
                  ER::ThoracicCage, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::Tubercle,
                  0.24f, 0.88f, 0.85f, 0.18f, 0.25f, 0.95f, 0, 0, 0, 9.0f, 7.5f, 0.45f, 0.65f, 130.0f, 320.0f);
  b.add_mid_bilat("Sternum", "TA2:1172", "Manubrium sterni — Facies posterior", "Posterior Manubrium (Infrahyoids)",
                  "M. sternohyoideus; M. sternothyroideus; Lig. sternoclaviculare posterius",
                  ER::ThoracicCage, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
                  0.28f, 0.84f, 0.15f, 0.12f, 0.10f, -0.98f, 0.70f, 0.70f, 0, 14.0f, 6.0f, 0.25f, 0.48f, 150.0f, 120.0f);
  b.add_mid_bilat("Sternum", "TA2:1176", "Corpus sterni — Origo m. pectoralis majoris", "Sternal Pectoralis Major Origin",
                  "M. pectoralis major (pars sternocostalis — anterior sternal half)",
                  ER::ThoracicCage, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
                  0.28f, 0.42f, 0.88f, 0.22f, 0.10f, 0.97f, 0, 0.98f, 0.18f, 44.0f, 9.5f, 0.42f, 0.62f, 680.0f, 740.0f);
  b.add_mid_bilat("Sternum", "TA2:1177", "Corpus sterni — Facies posterior (Transversus Thoracis)", "Posterior Sternal Body",
                  "M. transversus thoracis (inner thoracic wall expiratory muscle)",
                  ER::ThoracicCage, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
                  0.24f, 0.28f, 0.18f, 0.15f, 0, -0.98f, 0, 0.98f, 0.18f, 32.0f, 8.0f, 0.20f, 0.42f, 320.0f, 180.0f);
  b.add_single("XiphoidProcess", "TA2:1178a", "Processus xiphoideus — Facies anterior", "Anterior Xiphoid (Rectus & Linea Alba)",
               "Linea alba; M. rectus abdominis (medial slips); Lig. costoxiphoideum",
               ER::ThoracicCage, EK::AponeurosisFascia, EH::Fibrocartilaginous, EM::EpicondyleProcess, 0,
               0.50f, 0.55f, 0.88f, 0, 0, 1.0f, 0, 1.0f, 0, 11.0f, 6.0f, 0.0f, 0.48f, 120.0f, 360.0f);
  b.add_single("XiphoidProcess", "TA2:1178b", "Processus xiphoideus — Facies posterior", "Posterior Xiphoid (Sternal Diaphragm)",
               "Diaphragma (pars sternalis); M. transversus thoracis",
               ER::ThoracicCage, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line, 0,
               0.50f, 0.48f, 0.12f, 0, -0.10f, -0.99f, 0, 1.0f, 0, 10.0f, 6.0f, 0.0f, 0.45f, 105.0f, 220.0f);

  // Rib 1: Iconic Lisfranc Scalene Tubercle + Subclavian/Costoclavicular landmarks (5 x 2 = 10)
  b.add_paired("Rib1", "TA2:1165", "Tuberculum musculi scaleni anterioris (Lisfranc)", "Scalene Tubercle of Lisfranc (Rib 1)",
               "M. scalenus anterior (separates subclavian vein anteriorly from subclavian artery posteriorly!)",
               ER::ThoracicCage, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.42f, 0.36f, 0.64f, -0.45f, 0.82f, 0.35f, 0, 0, 0, 7.5f, 5.5f, 1.15f, 0.78f, 95.0f, 240.0f);
  b.add_paired("Rib1", "TA2:1166", "Impressio musculi scaleni medii (Costa I)", "Scalenus Medius Impression (Rib 1)",
               "M. scalenus medius (posterior to sulcus arteriae subclaviae)",
               ER::ThoracicCage, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Tuberosity,
               0.76f, 0.62f, 0.36f, 0.25f, 0.94f, -0.22f, 0.35f, 0.45f, -0.82f, 11.0f, 6.5f, 0.65f, 0.68f, 130.0f, 220.0f);
  b.add_paired("Rib1", "TA2:1164", "Impressio lig. costoclavicularis (Costa I)", "Costoclavicular & Subclavius Origin",
               "Lig. costoclaviculare (rhomboid lig); M. subclavius", ER::ThoracicCage, EK::Ligament,
               EH::Fibrocartilaginous, EM::Tuberosity,
               0.24f, 0.18f, 0.88f, 0.10f, 0.92f, 0.38f, 0, 0, 0, 9.0f, 6.0f, 0.55f, 0.72f, 115.0f, 480.0f);
  b.add_paired("Rib1", "TA2:1163", "Margo externus costae I — M. serratus anterior", "Rib 1 Serratus Anterior 1st Slip",
               "M. serratus anterior (1st digitation)", ER::ThoracicCage, EK::MuscleOrigin,
               EH::FibrousPeriosteal, EM::Tuberosity,
               0.88f, 0.46f, 0.52f, 0.96f, 0.25f, 0.12f, 0, 0, 0, 8.5f, 5.0f, 0.45f, 0.58f, 88.0f, 165.0f);
  b.add_paired("Rib1", "TA2:1158", "Tuberculum costae I", "Costal Tubercle (Rib 1)",
               "Lig. costotransversarium laterale; M. levator costae", ER::ThoracicCage, EK::Ligament,
               EH::Fibrocartilaginous, EM::Tubercle,
               0.42f, 0.84f, 0.08f, 0.25f, 0.30f, -0.92f, 0, 0, 0, 6.5f, 5.5f, 0.55f, 0.62f, 74.0f, 290.0f);

  // Rib 2: Iconic Tuberositas m. serrati anterioris (3 x 2 = 6)
  b.add_paired("Rib2", "TA2:1167", "Tuberositas musculi serrati anterioris (Costa II)", "Serratus Anterior Tuberosity (Rib 2)",
               "M. serratus anterior (prominent 1st/2nd digitation rough boss!); M. scalenus posterior",
               ER::ThoracicCage, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Tuberosity,
               0.88f, 0.48f, 0.48f, 0.92f, 0.32f, 0.20f, 0.25f, -0.25f, 0.93f, 16.0f, 6.5f, 1.05f, 0.82f, 185.0f, 310.0f);
  b.add_paired("Rib2", "TA2:1167p", "Impressio m. scaleni posterioris (Costa II)", "Scalenus Posterior Insertion (Rib 2)",
               "M. scalenus posterior; M. serratus posterior superior", ER::ThoracicCage, EK::MuscleInsertion,
               EH::FibrousPeriosteal, EM::Tubercle,
               0.78f, 0.68f, 0.28f, 0.72f, 0.52f, -0.45f, 0, 0, 0, 9.0f, 5.5f, 0.55f, 0.64f, 95.0f, 195.0f);
  b.add_paired("Rib2", "TA2:1159", "Angulus & Tuberculum costae II", "Rib 2 Costal Angle & Tubercle",
               "Lig. costotransversarium; M. iliocostalis cervicis/thoracis", ER::ThoracicCage, EK::Ligament,
               EH::FibrousPeriosteal, EM::Crest,
               0.50f, 0.82f, 0.08f, 0.35f, 0.20f, -0.91f, 0.85f, -0.35f, 0.38f, 12.0f, 5.0f, 0.45f, 0.58f, 110.0f, 260.0f);

  // Ribs 3..10 (8 ribs x 3 paired sites = 48 sites)
  for (int r = 3; r <= 10; ++r) {
    const std::string bn = "Rib" + std::to_string(r);
    const std::string ta = "TA2:116" + std::to_string(r);
    const char* lat_musc = (r <= 5)
        ? "M. pectoralis minor (R3-R5); M. serratus anterior; Mm. intercostales"
        : ((r <= 8)
               ? "M. serratus anterior (R5-R8); M. obliquus externus abdominis (interdigitating slips)"
               : "M. obliquus externus abdominis; M. latissimus dorsi (R9-R10); M. serratus posterior inferior; Diaphragma");
    b.add_paired(bn.c_str(), (ta + "a").c_str(), ("Angulus costae " + std::to_string(r)).c_str(),
                 ("Rib " + std::to_string(r) + " Costal Angle (Iliocostalis)").c_str(),
                 "M. iliocostalis thoracis; M. longissimus thoracis; Fascia thoracolumbalis",
                 ER::ThoracicCage, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Crest,
                 0.62f, 0.72f, 0.08f, 0.38f, 0.15f, -0.91f, 0.75f, -0.55f, 0.35f,
                 14.0f, 5.5f, 0.45f, 0.62f, 125.0f, 240.0f);
    b.add_paired(bn.c_str(), (ta + "l").c_str(), ("Corpus costae " + std::to_string(r) + " — Facies externa").c_str(),
                 ("Rib " + std::to_string(r) + " Lateral Shaft Slip").c_str(),
                 lat_musc, ER::ThoracicCage, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
                 0.94f, 0.45f, 0.52f, 0.96f, 0.10f, 0.25f, 0.18f, -0.45f, 0.87f,
                 22.0f, 5.5f, 0.35f, 0.55f, 165.0f, 260.0f);
    b.add_paired(bn.c_str(), (ta + "s").c_str(), ("Sulcus costae " + std::to_string(r)).c_str(),
                 ("Rib " + std::to_string(r) + " Costal Groove & Intercostals").c_str(),
                 (r >= 7) ? "Mm. intercostales externi/interni/intimi; Diaphragma (pars costalis internal)"
                          : "Mm. intercostales externi, interni & intimi",
                 ER::ThoracicCage, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Sulcus,
                 0.84f, 0.34f, 0.48f, -0.78f, -0.55f, -0.28f, 0.30f, -0.42f, 0.85f,
                 26.0f, 4.5f, 0.0f, 0.42f, 190.0f, 180.0f);
  }
  // Floating Ribs 11..12 (2 x 2 paired = 8 sites)
  for (int r = 11; r <= 12; ++r) {
    const std::string bn = "Rib" + std::to_string(r);
    b.add_paired(bn.c_str(), (r == 11 ? "TA2:1168a" : "TA2:1169a"),
                 ("Corpus costae " + std::to_string(r) + " — Margo inferior").c_str(),
                 ("Rib " + std::to_string(r) + " Quadratus / Oblique Anchor").c_str(),
                 (r == 12) ? "M. quadratus lumborum; Lig. lumbocostale; Lig. arcuatum laterale; M. latissimus dorsi"
                           : "M. serratus posterior inferior; M. obliquus externus & internus abdominis; M. latissimus dorsi",
                 ER::ThoracicCage, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Crest,
                 0.62f, 0.46f, 0.44f, 0.45f, -0.75f, -0.48f, 0.80f, -0.45f, 0.38f,
                 18.0f, 5.0f, 0.30f, 0.58f, 150.0f, 310.0f);
    b.add_paired(bn.c_str(), (r == 11 ? "TA2:1168b" : "TA2:1169b"),
                 ("Facies interna costae " + std::to_string(r)).c_str(),
                 ("Rib " + std::to_string(r) + " Costal Diaphragm & Transversus").c_str(),
                 "Diaphragma (pars costalis); M. transversus abdominis", ER::ThoracicCage, EK::MuscleOrigin,
                 EH::FibrousPeriosteal, EM::Line,
                 0.74f, 0.42f, 0.56f, -0.50f, 0.15f, 0.85f, 0.78f, -0.42f, 0.45f,
                 18.0f, 4.5f, 0.0f, 0.45f, 130.0f, 220.0f);
  }

  // =========================================================================
  // 4. SHOULDER GIRDLE: CLAVICULA & SCAPULA (29 x 2 = 58 sites!)
  // =========================================================================
  // Clavicula_L / Clavicula_R (9 x 2 = 18)
  b.add_paired("Clavicula", "TA2:1184", "Impressio ligamenti costoclavicularis", "Costoclavicular Ligament Impression",
               "Lig. costoclaviculare (rhomboid ligament — rough inferior oval pit!)",
               ER::ShoulderGirdle, EK::Ligament, EH::Fibrocartilaginous, EM::Fossa,
               0.14f, 0.16f, 0.68f, -0.10f, -0.96f, 0.25f, 0.94f, 0.10f, -0.32f, 12.0f, 6.0f, -0.95f, 0.88f, 155.0f, 680.0f);
  b.add_paired("Clavicula", "TA2:1185a", "Clavicula — Origo m. pectoralis majoris", "Clavicular Pectoralis Major Origin",
               "M. pectoralis major (pars clavicularis — anterior medial half)",
               ER::ShoulderGirdle, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.30f, 0.44f, 0.90f, 0.12f, -0.10f, 0.98f, 0.95f, 0.12f, -0.28f, 26.0f, 6.5f, 0.65f, 0.74f, 340.0f, 520.0f);
  b.add_paired("Clavicula", "TA2:1185b", "Clavicula — Origo m. sternocleidomastoidei", "SCM Clavicular Head Origin",
               "M. sternocleidomastoideus (caput claviculare — superior medial third)",
               ER::ShoulderGirdle, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.22f, 0.84f, 0.66f, -0.10f, 0.96f, -0.25f, 0.94f, 0.12f, -0.30f, 18.0f, 5.5f, 0.50f, 0.65f, 195.0f, 290.0f);
  b.add_paired("Clavicula", "TA2:1185c", "Sulcus musculi subclavii", "Subclavian Groove (Inferior Shaft)",
               "M. subclavius; Fascia clavipectoralis", ER::ShoulderGirdle, EK::MuscleInsertion,
               EH::FibrousPeriosteal, EM::Sulcus,
               0.52f, 0.22f, 0.50f, 0.05f, -0.98f, -0.15f, 0.94f, 0.12f, -0.32f, 24.0f, 4.5f, -0.75f, 0.52f, 210.0f, 145.0f);
  b.add_paired("Clavicula", "TA2:1187", "Tuberculum conoideum claviculae", "Conoid Tubercle (Coracoclavicular Lig)",
               "Lig. conoideum (posterior vertical coracoclavicular load suspender!)",
               ER::ShoulderGirdle, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
               0.74f, 0.28f, 0.14f, 0.15f, -0.76f, -0.63f, 0, 0, 0, 8.0f, 6.5f, 1.45f, 0.86f, 125.0f, 740.0f);
  b.add_paired("Clavicula", "TA2:1188", "Linea trapezoidea claviculae", "Trapezoid Line (Coracoclavicular Lig)",
               "Lig. trapezoideum (anterior oblique coracoclavicular ridge)",
               ER::ShoulderGirdle, EK::Ligament, EH::Fibrocartilaginous, EM::Crest,
               0.85f, 0.26f, 0.42f, 0.22f, -0.94f, 0.24f, 0.82f, 0.12f, 0.56f, 14.0f, 5.0f, 0.95f, 0.82f, 145.0f, 680.0f);
  b.add_paired("Clavicula", "TA2:1189a", "Clavicula — Tuberculum deltoideum", "Deltoid Tubercle (Lateral Anterior)",
               "M. deltoideus (pars clavicularis — anterior lateral third)",
               ER::ShoulderGirdle, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Tubercle,
               0.82f, 0.52f, 0.72f, 0.25f, 0.05f, 0.96f, 0.85f, 0.12f, 0.50f, 18.0f, 6.0f, 0.78f, 0.78f, 230.0f, 440.0f);
  b.add_paired("Clavicula", "TA2:1189b", "Clavicula — Insertio m. trapezii", "Clavicular Trapezius Insertion",
               "M. trapezius (pars descendens — posterior superior lateral third)",
               ER::ShoulderGirdle, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Crest,
               0.84f, 0.76f, 0.18f, 0.15f, 0.65f, -0.74f, 0.85f, 0.15f, 0.50f, 20.0f, 6.0f, 0.65f, 0.74f, 245.0f, 490.0f);
  b.add_paired("Clavicula", "TA2:1186", "Extremitas acromialis — Capsula AC", "Acromioclavicular Capsule Rim",
               "Lig. acromioclaviculare superius/inferius; Capsula AC", ER::ShoulderGirdle, EK::JointCapsule,
               EH::Fibrocartilaginous, EM::Crest,
               0.96f, 0.58f, 0.36f, 0.78f, 0.58f, -0.22f, 0, 0, 0, 8.0f, 6.0f, 0.35f, 0.55f, 110.0f, 520.0f);

  // Scapula_L / Scapula_R (20 x 2 = 40)
  b.add_paired("Scapula", "TA2:1214", "Tuberculum supraglenoidale", "Supraglenoid Tubercle (Biceps Long Head)",
               "M. biceps brachii (caput longum); Labrum glenoidale superius",
               ER::ShoulderGirdle, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::Tubercle,
               0.82f, 0.78f, 0.68f, 0.58f, 0.76f, 0.28f, 0, 0, 0, 7.5f, 6.0f, 1.15f, 0.80f, 95.0f, 410.0f);
  b.add_paired("Scapula", "TA2:1215", "Tuberculum infraglenoidale", "Infraglenoid Tubercle (Triceps Long Head)",
               "M. triceps brachii (caput longum — rough triangular boss beneath glenoid!)",
               ER::ShoulderGirdle, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::Tubercle,
               0.76f, 0.56f, 0.56f, 0.68f, -0.72f, 0.14f, 0.45f, -0.88f, 0.15f, 10.0f, 6.5f, 1.25f, 0.84f, 155.0f, 620.0f);
  b.add_paired("Scapula", "TA2:1213", "Margo glenoidalis — Capsula GH", "Glenohumeral Capsule & Labrum Margin",
               "Labrum glenoidale; Ligg. glenohumeralia sup./med./inf.; Lig. coracohumerale",
               ER::ShoulderGirdle, EK::JointCapsule, EH::Fibrocartilaginous, EM::Crest,
               0.84f, 0.68f, 0.66f, 0.85f, 0.10f, 0.50f, 0, 1.0f, 0, 15.0f, 5.0f, 0.35f, 0.55f, 240.0f, 780.0f);
  b.add_paired("Scapula", "TA2:1217a", "Processus coracoideus — Apex", "Coracoid Process Apex (Conjoint Tendon)",
               "M. biceps brachii (caput breve); M. coracobrachialis",
               ER::ShoulderGirdle, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.76f, 0.86f, 0.94f, 0.38f, -0.12f, 0.92f, 0, 0, 0, 9.0f, 7.0f, 0.85f, 0.78f, 145.0f, 480.0f);
  b.add_paired("Scapula", "TA2:1217b", "Processus coracoideus — Margo medialis", "Coracoid Medial Border (Pec Minor)",
               "M. pectoralis minor (insertion)", ER::ShoulderGirdle, EK::MuscleInsertion,
               EH::Fibrocartilaginous, EM::Crest,
               0.64f, 0.86f, 0.86f, -0.68f, 0.48f, 0.55f, 0.62f, 0.15f, 0.77f, 11.0f, 5.5f, 0.65f, 0.72f, 125.0f, 340.0f);
  b.add_paired("Scapula", "TA2:1217c", "Processus coracoideus — Knuckle / Basis", "Coracoid Base (CC & CA Ligaments)",
               "Lig. conoideum; Lig. trapezoideum; Lig. coracoacromiale; Lig. coracohumerale",
               ER::ShoulderGirdle, EK::Ligament, EH::Fibrocartilaginous, EM::Tuberosity,
               0.68f, 0.90f, 0.76f, 0.15f, 0.95f, 0.25f, 0.75f, 0.20f, 0.62f, 13.0f, 6.5f, 0.85f, 0.82f, 190.0f, 920.0f);
  b.add_paired("Scapula", "TA2:1197", "Spina scapulae — Labium superius", "Scapular Spine Superior Lip (Trapezius)",
               "M. trapezius (pars transversa & ascendens)", ER::ShoulderGirdle, EK::MuscleInsertion,
               EH::FibrousPeriosteal, EM::Crest,
               0.52f, 0.82f, 0.16f, 0.05f, 0.58f, -0.80f, 0.92f, 0.36f, 0.14f, 44.0f, 6.5f, 1.05f, 0.84f, 520.0f, 780.0f);
  b.add_paired("Scapula", "TA2:1198", "Spina scapulae — Labium inferius", "Scapular Spine Inferior Lip (Deltoid)",
               "M. deltoideus (pars spinalis / posterior head)", ER::ShoulderGirdle, EK::MuscleOrigin,
               EH::FibrousPeriosteal, EM::Crest,
               0.56f, 0.76f, 0.14f, 0.08f, -0.52f, -0.85f, 0.92f, 0.36f, 0.14f, 44.0f, 6.5f, 1.15f, 0.86f, 540.0f, 840.0f);
  b.add_paired("Scapula", "TA2:1199", "Tuberculum deltoideum spinae scapulae", "Deltoid Tubercle of Scapular Spine",
               "M. trapezius (pars ascendens tendinous insertion apex)",
               ER::ShoulderGirdle, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.36f, 0.76f, 0.12f, -0.10f, 0.20f, -0.97f, 0, 0, 0, 10.0f, 7.5f, 1.25f, 0.82f, 145.0f, 460.0f);
  b.add_paired("Scapula", "TA2:1200", "Acromion — Margo lateralis & Apex", "Acromion Lateral Rim (Middle Deltoid)",
               "M. deltoideus (pars acromialis — multipennate power abductor!); Lig. coracoacromiale; Lig. AC",
               ER::ShoulderGirdle, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::Crest,
               0.92f, 0.92f, 0.56f, 0.84f, 0.35f, 0.42f, 0.30f, 0.18f, 0.94f, 20.0f, 7.5f, 0.95f, 0.84f, 380.0f, 920.0f);
  b.add_paired("Scapula", "TA2:1196", "Fossa supraspinata", "Supraspinous Fossa",
               "M. supraspinatus (medial 2/3 muscular origin); Fascia supraspinata",
               ER::ShoulderGirdle, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Fossa,
               0.36f, 0.88f, 0.36f, -0.15f, 0.75f, -0.64f, 0.92f, 0.25f, 0.28f, 32.0f, 14.0f, -0.65f, 0.45f, 880.0f, 520.0f);
  b.add_paired("Scapula", "TA2:1201", "Fossa infraspinata", "Infraspinous Fossa",
               "M. infraspinatus (broad multipennate origin); Fascia infraspinata",
               ER::ShoulderGirdle, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Fossa,
               0.36f, 0.46f, 0.24f, -0.18f, -0.15f, -0.97f, 0.45f, 0.88f, 0.15f, 42.0f, 22.0f, -0.55f, 0.50f, 2400.0f, 780.0f);
  b.add_paired("Scapula", "TA2:1194", "Fossa subscapularis — Lineae musculares", "Subscapular Fossa Intramuscular Ridges",
               "M. subscapularis (oblique multipennate tendinous septa ridges!)",
               ER::ShoulderGirdle, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.38f, 0.48f, 0.42f, -0.20f, -0.10f, 0.97f, 0.82f, 0.52f, 0.22f, 38.0f, 18.0f, 0.65f, 0.68f, 2600.0f, 1150.0f);
  b.add_paired("Scapula", "TA2:1209", "Angulus superior scapulae", "Superior Angle of Scapula (Levator)",
               "M. levator scapulae (principal superior-angle insertion)",
               ER::ShoulderGirdle, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::EpicondyleProcess,
               0.08f, 0.92f, 0.34f, -0.82f, 0.52f, -0.22f, 0, 0, 0, 11.0f, 7.0f, 0.75f, 0.72f, 165.0f, 340.0f);
  b.add_paired("Scapula", "TA2:1203a", "Margo medialis — Trigonum spinae", "Medial Border Root of Spine (Rhomboid Minor)",
               "M. rhomboideus minor", ER::ShoulderGirdle, EK::MuscleInsertion,
               EH::FibrousPeriosteal, EM::Crest,
               0.06f, 0.72f, 0.20f, -0.88f, 0.08f, -0.46f, 0.10f, 0.98f, 0.14f, 14.0f, 5.5f, 0.65f, 0.70f, 145.0f, 260.0f);
  b.add_paired("Scapula", "TA2:1203b", "Margo medialis inferior", "Lower Medial Border (Rhomboid Major)",
               "M. rhomboideus major (fibrous arch insertion)", ER::ShoulderGirdle, EK::MuscleInsertion,
               EH::FibrousPeriosteal, EM::Crest,
               0.08f, 0.36f, 0.22f, -0.86f, -0.15f, -0.48f, 0.18f, 0.97f, 0.12f, 34.0f, 6.0f, 0.72f, 0.74f, 340.0f, 480.0f);
  b.add_paired("Scapula", "TA2:1203c", "Margo medialis — Facies costalis (Serratus)", "Anterior Medial Border (Serratus Anterior)",
               "M. serratus anterior (inferior angle & entire anterior vertebral border!)",
               ER::ShoulderGirdle, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Crest,
               0.10f, 0.34f, 0.36f, -0.78f, -0.18f, 0.60f, 0.20f, 0.96f, 0.14f, 42.0f, 7.5f, 0.62f, 0.72f, 580.0f, 760.0f);
  b.add_paired("Scapula", "TA2:1208", "Angulus inferior scapulae", "Inferior Angle (Teres Major & Latissimus)",
               "M. teres major (oval posterior boss); M. latissimus dorsi (scapular slip)",
               ER::ShoulderGirdle, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Tuberosity,
               0.24f, 0.08f, 0.28f, 0.35f, -0.62f, -0.70f, 0.55f, 0.78f, 0.28f, 16.0f, 10.0f, 0.95f, 0.80f, 320.0f, 540.0f);
  b.add_paired("Scapula", "TA2:1204", "Margo lateralis scapulae", "Lateral (Axillary) Border (Teres Minor)",
               "M. teres minor (upper 2/3 posterior pillar); M. teres major (lower 1/3)",
               ER::ShoulderGirdle, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.54f, 0.36f, 0.42f, 0.78f, -0.40f, -0.48f, 0.55f, 0.80f, 0.22f, 34.0f, 7.5f, 0.85f, 0.76f, 420.0f, 460.0f);
  b.add_paired("Scapula", "TA2:1206", "Incisura scapulae", "Suprascapular Notch (Omohyoid & STSL)",
               "Lig. transversum scapulae superius; M. omohyoideus (venter inferior)",
               ER::ShoulderGirdle, EK::Ligament, EH::FibrousPeriosteal, EM::Sulcus,
               0.48f, 0.90f, 0.56f, -0.10f, 0.96f, 0.25f, 0, 0, 0, 8.0f, 5.0f, -0.45f, 0.50f, 65.0f, 110.0f);

  // =========================================================================
  // 5. ARM & FOREARM: HUMERUS, RADIUS & ULNA (42 x 2 = 84 sites!)
  // =========================================================================
  // Humerus_L / Humerus_R (21 x 2 = 42)
  b.add_paired("Humerus", "TA2:1224a", "Tuberculum majus — Impressio superior", "Greater Tubercle Superior Facet (Supraspinatus)",
               "M. supraspinatus (primary rotator-cuff abduction footprint!)",
               ER::ArmForearm, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.76f, 0.97f, 0.54f, 0.58f, 0.78f, 0.22f, 0, 0, 0, 10.0f, 7.5f, 0.85f, 0.82f, 175.0f, 680.0f);
  b.add_paired("Humerus", "TA2:1224b", "Tuberculum majus — Impressio media", "Greater Tubercle Middle Facet (Infraspinatus)",
               "M. infraspinatus (primary external rotator footprint)",
               ER::ArmForearm, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.82f, 0.95f, 0.36f, 0.78f, 0.32f, -0.54f, 0, 0, 0, 11.0f, 7.5f, 0.85f, 0.82f, 210.0f, 720.0f);
  b.add_paired("Humerus", "TA2:1224c", "Tuberculum majus — Impressio inferior", "Greater Tubercle Inferior Facet (Teres Minor)",
               "M. teres minor", ER::ArmForearm, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.78f, 0.91f, 0.26f, 0.65f, -0.18f, -0.74f, 0, 0, 0, 9.0f, 6.5f, 0.75f, 0.76f, 135.0f, 340.0f);
  b.add_paired("Humerus", "TA2:1225", "Tuberculum minus humeri", "Lesser Tubercle (Subscapularis)",
               "M. subscapularis (largest rotator-cuff muscle!); Lig. transversum humeri",
               ER::ArmForearm, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.46f, 0.92f, 0.88f, -0.18f, 0.15f, 0.97f, 0, 0, 0, 11.0f, 8.5f, 1.15f, 0.85f, 260.0f, 1150.0f);
  b.add_paired("Humerus", "TA2:1226", "Sulcus intertubercularis (Bicipitalis)", "Intertubercular (Bicipital) Groove",
               "Tendo capitis longi m. bicipitis brachii (gliding pulley); M. latissimus dorsi (floor)",
               ER::ArmForearm, EK::TendonGroove, EH::OsteofibrousGroove, EM::Sulcus,
               0.60f, 0.88f, 0.88f, 0.22f, 0.05f, 0.97f, 0.05f, 0.99f, 0.08f, 24.0f, 5.0f, -0.65f, 0.45f, 220.0f, 440.0f);
  b.add_paired("Humerus", "TA2:1227", "Crista tuberculi majoris (Lateral Lip)", "Crest of Greater Tubercle (Pectoralis Major)",
               "M. pectoralis major (bilaminar folded power tendon insertion!)",
               ER::ArmForearm, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Crest,
               0.68f, 0.80f, 0.84f, 0.46f, 0.0, 0.88f, 0.08f, 0.99f, 0.06f, 28.0f, 5.5f, 1.05f, 0.86f, 310.0f, 1350.0f);
  b.add_paired("Humerus", "TA2:1228", "Crista tuberculi minoris (Medial Lip)", "Crest of Lesser Tubercle (Teres Major)",
               "M. teres major (medial bicipital lip)", ER::ArmForearm, EK::MuscleInsertion,
               EH::FibrousPeriosteal, EM::Crest,
               0.48f, 0.80f, 0.78f, -0.45f, 0.0, 0.89f, 0.06f, 0.99f, 0.06f, 24.0f, 5.0f, 0.90f, 0.80f, 220.0f, 640.0f);
  b.add_paired("Humerus", "TA2:1234", "Tuberositas deltoidea", "Deltoid Tuberosity (V-Shaped Boss)",
               "M. deltoideus (all three heads converging into rugged lateral V-crest!)",
               ER::ArmForearm, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Tuberosity,
               0.78f, 0.56f, 0.56f, 0.94f, 0.0, 0.34f, 0.06f, 0.99f, 0.08f, 26.0f, 8.5f, 0.75f, 0.92f, 460.0f, 1450.0f);
  b.add_paired("Humerus", "TA2:1233", "Impressio m. coracobrachialis", "Coracobrachialis Mid-Medial Impression",
               "M. coracobrachialis (mid-medial shaft opposite deltoid tuberosity)",
               ER::ArmForearm, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Line,
               0.34f, 0.54f, 0.52f, -0.96f, 0.0, 0.25f, 0, 1.0f, 0, 20.0f, 5.5f, 0.55f, 0.68f, 185.0f, 290.0f);
  b.add_paired("Humerus", "TA2:1235", "Sulcus nervi radialis (Spiral Groove)", "Radial Spiral Groove & Triceps Borders",
               "M. triceps brachii (caput laterale above, caput mediale below); N. radialis track",
               ER::ArmForearm, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Sulcus,
               0.58f, 0.52f, 0.22f, 0.42f, 0.0, -0.90f, 0.48f, -0.86f, 0.15f, 34.0f, 7.5f, -0.75f, 0.54f, 480.0f, 620.0f);
  b.add_paired("Humerus", "TA2:1232", "Facies anteromedialis/lateralis (Brachialis)", "Distal Anterior Shaft (Brachialis Origin)",
               "M. brachialis (broad lower half anterior humeral shaft)",
               ER::ArmForearm, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Fossa,
               0.54f, 0.30f, 0.76f, 0.10f, 0.0, 0.99f, 0, 1.0f, 0, 38.0f, 13.0f, 0.25f, 0.52f, 980.0f, 780.0f);
  b.add_paired("Humerus", "TA2:1231", "Crista supracondylaris lateralis", "Lateral Supracondylar Ridge",
               "M. brachioradialis (upper 2/3); M. extensor carpi radialis longus (lower 1/3); Lateral septum",
               ER::ArmForearm, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.86f, 0.18f, 0.46f, 0.95f, 0.08f, 0.28f, 0.24f, -0.96f, 0.06f, 30.0f, 5.5f, 1.20f, 0.84f, 320.0f, 460.0f);
  b.add_paired("Humerus", "TA2:1230", "Crista supracondylaris medialis", "Medial Supracondylar Ridge",
               "M. pronator teres (humeral head); Septum intermusculare brachii mediale",
               ER::ArmForearm, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.24f, 0.18f, 0.48f, -0.95f, 0.08f, 0.28f, -0.22f, -0.97f, 0.06f, 26.0f, 5.0f, 0.95f, 0.78f, 240.0f, 340.0f);
  b.add_paired("Humerus", "TA2:1244", "Epicondylus medialis (Common Flexor Origin)", "Medial Epicondyle (Flexor-Pronator)",
               "M. pronator teres; M. FCR; M. palmaris longus; M. FCU; M. FDS; Lig. collaterale ulnare (UCL!)",
               ER::ArmForearm, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.08f, 0.08f, 0.48f, -0.90f, -0.18f, 0.38f, 0, 0, 0, 10.5f, 9.0f, 1.15f, 0.88f, 290.0f, 960.0f);
  b.add_paired("Humerus", "TA2:1245", "Sulcus nervi ulnaris (Cubital Tunnel)", "Ulnar Nerve Groove (Post. Med. Epicondyle)",
               "Retinaculum cubitale (Osborne ligament); N. ulnaris pulley",
               ER::ArmForearm, EK::TendonGroove, EH::OsteofibrousGroove, EM::Sulcus,
               0.14f, 0.08f, 0.24f, -0.45f, -0.15f, -0.88f, 0.08f, 0.98f, 0.12f, 11.0f, 4.5f, -0.75f, 0.42f, 95.0f, 120.0f);
  b.add_paired("Humerus", "TA2:1246", "Epicondylus lateralis (Common Extensor Origin)", "Lateral Epicondyle (Extensor-Supinator)",
               "M. ECRB; M. EDC; M. EDM; M. ECU; M. supinator; M. anconeus; Lig. collaterale radiale (LCL!)",
               ER::ArmForearm, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.92f, 0.08f, 0.46f, 0.90f, -0.18f, 0.38f, 0, 0, 0, 10.0f, 8.5f, 1.05f, 0.86f, 250.0f, 720.0f);
  b.add_paired("Humerus", "TA2:1242", "Fossa olecrani — Margo capsularis", "Olecranon Fossa & Posterior Capsule",
               "Capsula articularis cubiti (posterior fold); M. articularis cubiti",
               ER::ArmForearm, EK::JointCapsule, EH::FibrousPeriosteal, EM::Fossa,
               0.48f, 0.11f, 0.22f, 0.0, 0.12f, -0.99f, 0, 0, 0, 12.0f, 10.0f, -0.75f, 0.45f, 240.0f, 280.0f);
  b.add_paired("Humerus", "TA2:1240", "Fossa coronoidea & Fossa radialis", "Coronoid & Radial Fossae (Ant. Capsule)",
               "Capsula articularis cubiti (anterior margin)", ER::ArmForearm, EK::JointCapsule,
               EH::FibrousPeriosteal, EM::Fossa,
               0.52f, 0.12f, 0.78f, 0.05f, 0.10f, 0.99f, 1.0f, 0, 0, 14.0f, 8.0f, -0.55f, 0.40f, 220.0f, 260.0f);
  b.add_paired("Humerus", "TA2:1221", "Collum anatomicum humeri — Capsula", "Anatomical Neck (Glenohumeral Capsule)",
               "Capsula articularis humeri (inferior axillary pouch & anterior/posterior bands)",
               ER::ArmForearm, EK::JointCapsule, EH::Fibrocartilaginous, EM::Sulcus,
               0.36f, 0.90f, 0.48f, -0.68f, -0.72f, 0.12f, 0.45f, 0.50f, 0.74f, 18.0f, 5.0f, -0.35f, 0.45f, 260.0f, 640.0f);
  b.add_paired("Humerus", "TA2:1236", "Facies posterior — Caput laterale tricipitis", "Posterior Proximal Crest (Triceps Lateral)",
               "M. triceps brachii (caput laterale linear oblique ridge)",
               ER::ArmForearm, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.68f, 0.72f, 0.24f, 0.55f, 0.05f, -0.83f, 0.35f, 0.92f, 0.12f, 28.0f, 5.5f, 0.70f, 0.72f, 280.0f, 680.0f);
  b.add_paired("Humerus", "TA2:1237", "Facies posterior — Caput mediale tricipitis", "Posterior Distal Shaft (Triceps Medial)",
               "M. triceps brachii (caput mediale broad triangular origin)",
               ER::ArmForearm, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.48f, 0.34f, 0.22f, -0.10f, 0.0, -0.99f, 0, 1.0f, 0, 36.0f, 11.0f, 0.25f, 0.50f, 680.0f, 590.0f);

  // Radius_L / Radius_R (10 x 2 = 20)
  b.add_paired("Radius", "TA2:1254", "Tuberositas radii (Bicipital Tuberosity)", "Radial Tuberosity (Biceps Brachii)",
               "M. biceps brachii (powerful supinator & elbow flexor tendon!); Bursa bicipitoradialis",
               ER::ArmForearm, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tuberosity,
               0.26f, 0.84f, 0.64f, -0.82f, 0.0, 0.56f, 0, 1.0f, 0, 13.0f, 7.5f, 0.85f, 0.88f, 230.0f, 980.0f);
  b.add_paired("Radius", "TA2:1259a", "Tuberositas pronatoria radii", "Pronator Tuberosity (Mid-Lateral Radius)",
               "M. pronator teres (rough convexity at maximum radial bow!)",
               ER::ArmForearm, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Tuberosity,
               0.88f, 0.52f, 0.56f, 0.95f, 0.0, 0.30f, 0, 1.0f, 0, 18.0f, 6.0f, 0.95f, 0.84f, 210.0f, 440.0f);
  b.add_paired("Radius", "TA2:1258", "Linea obliqua anterior radii", "Anterior Oblique Line (FDS Radial Head)",
               "M. flexor digitorum superficialis (caput radiale); M. supinator (superior margin)",
               ER::ArmForearm, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.48f, 0.72f, 0.86f, 0.22f, 0.0, 0.97f, 0.62f, -0.78f, 0.08f, 24.0f, 4.5f, 0.65f, 0.66f, 195.0f, 340.0f);
  b.add_paired("Radius", "TA2:1256", "Facies lateralis proximalis (Supinator)", "Proximal Lateral Radius (Supinator Wrap)",
               "M. supinator (superficial & deep heads wrapping neck/upper third)",
               ER::ArmForearm, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Line,
               0.84f, 0.78f, 0.44f, 0.92f, 0.0, -0.38f, 0, 1.0f, 0, 22.0f, 7.5f, 0.45f, 0.62f, 310.0f, 310.0f);
  b.add_paired("Radius", "TA2:1257", "Facies anterior radii (FPL Origin)", "Anterior Radial Shaft (FPL)",
               "M. flexor pollicis longus (middle half anterior surface)",
               ER::ArmForearm, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Fossa,
               0.52f, 0.42f, 0.86f, 0.05f, 0.0, 0.99f, 0, 1.0f, 0, 36.0f, 7.5f, 0.20f, 0.48f, 410.0f, 290.0f);
  b.add_paired("Radius", "TA2:1260", "Facies posterior radii (APL & EPB)", "Posterior Radial Shaft (APL & EPB)",
               "M. abductor pollicis longus; M. extensor pollicis brevis",
               ER::ArmForearm, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.56f, 0.44f, 0.18f, 0.15f, 0.0, -0.98f, 0, 1.0f, 0, 32.0f, 7.0f, 0.35f, 0.55f, 340.0f, 240.0f);
  b.add_paired("Radius", "TA2:1261", "Margo interosseus radii", "Interosseous Crest of Radius",
               "Membrana interossea antebrachii (central band oblique load transfer!)",
               ER::ArmForearm, EK::Ligament, EH::FibrousPeriosteal, EM::Crest,
               0.18f, 0.48f, 0.50f, -0.98f, 0.0, 0.15f, 0, 1.0f, 0, 56.0f, 4.5f, 1.05f, 0.78f, 420.0f, 860.0f);
  b.add_paired("Radius", "TA2:1262", "Facies anterior distalis (Pronator Quadratus)", "Distal Anterior Radius (Pronator Quadratus)",
               "M. pronator quadratus (distal quarter broad insertion)",
               ER::ArmForearm, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Fossa,
               0.50f, 0.14f, 0.86f, 0.0, 0.0, 0.99f, 0, 1.0f, 0, 18.0f, 10.0f, -0.35f, 0.52f, 310.0f, 220.0f);
  b.add_paired("Radius", "TA2:1264", "Processus styloideus radii (Base & Apex)", "Radial Styloid (Brachioradialis & RCL)",
               "M. brachioradialis (base); Lig. collaterale carpi radiale; Retinaculum extensorum",
               ER::ArmForearm, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.92f, 0.08f, 0.54f, 0.92f, -0.35f, 0.15f, 0, 1.0f, 0, 11.0f, 6.0f, 0.85f, 0.76f, 145.0f, 420.0f);
  b.add_paired("Radius", "TA2:1265", "Tuberculum dorsale radii (Lister's Tubercle)", "Lister's Dorsal Tubercle (EPL Pulley)",
               "Tendo m. extensoris pollicis longi (3rd dorsal compartment pulley); Retinaculum extensorum",
               ER::ArmForearm, EK::TendonGroove, EH::OsteofibrousGroove, EM::Tubercle,
               0.58f, 0.09f, 0.14f, 0.10f, -0.10f, -0.98f, 0, 1.0f, 0, 9.0f, 5.0f, 1.35f, 0.78f, 95.0f, 210.0f);

  // Ulna_L / Ulna_R (11 x 2 = 22)
  b.add_paired("Ulna", "TA2:1269", "Olecranon — Facies superior & posterior", "Olecranon Process (Triceps Brachii)",
               "M. triceps brachii (massive fibrocartilaginous insertion!); Bursa olecrani",
               ER::ArmForearm, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tuberosity,
               0.50f, 0.96f, 0.22f, 0.0, 0.62f, -0.78f, 1.0f, 0, 0, 13.0f, 9.5f, 1.25f, 0.88f, 340.0f, 1850.0f);
  b.add_paired("Ulna", "TA2:1270", "Facies lateralis olecrani (Anconeus)", "Lateral Olecranon (Anconeus Insertion)",
               "M. anconeus (triangular posterolateral upper ulna)",
               ER::ArmForearm, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Fossa,
               0.82f, 0.88f, 0.26f, 0.75f, 0.05f, -0.65f, 0, 1.0f, 0, 18.0f, 7.5f, -0.45f, 0.55f, 210.0f, 165.0f);
  b.add_paired("Ulna", "TA2:1272", "Tuberositas ulnae (Coronoid Base)", "Ulnar Tuberosity (Brachialis Insertion)",
               "M. brachialis (rough triangular prominence below coronoid!); Chorda obliqua",
               ER::ArmForearm, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tuberosity,
               0.48f, 0.82f, 0.88f, 0.0, -0.12f, 0.99f, 0, 1.0f, 0, 14.0f, 8.0f, 0.85f, 0.86f, 260.0f, 840.0f);
  b.add_paired("Ulna", "TA2:1271s", "Tuberculum sublime ulnae", "Sublime Tubercle (Anterior UCL & FDS)",
               "Lig. collaterale ulnare (anterior bundle — valgus elbow stabilizer!); M. FDS ulnar head; M. pronator teres",
               ER::ArmForearm, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
               0.18f, 0.85f, 0.76f, -0.88f, 0.05f, 0.46f, 0, 0, 0, 7.5f, 6.0f, 1.05f, 0.82f, 105.0f, 620.0f);
  b.add_paired("Ulna", "TA2:1275", "Crista musculi supinatoris", "Supinator Crest of Ulna",
               "M. supinator (deep ulnar crest origin); Lig. annulare radii (posterior attachment)",
               ER::ArmForearm, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.86f, 0.80f, 0.46f, 0.92f, 0.0, -0.38f, 0, 1.0f, 0, 18.0f, 5.0f, 1.15f, 0.80f, 165.0f, 340.0f);
  b.add_paired("Ulna", "TA2:1278", "Margo posterior ulnae (Subcutaneous Crest)", "Posterior Subcutaneous Border of Ulna",
               "Aponeurosis m. FCU, m. ECU & m. FDP (sharp dorsal palpable crest!)",
               ER::ArmForearm, EK::AponeurosisFascia, EH::FibrousPeriosteal, EM::Crest,
               0.46f, 0.48f, 0.14f, -0.20f, 0.0, -0.98f, 0, 1.0f, 0, 68.0f, 4.5f, 0.95f, 0.78f, 520.0f, 640.0f);
  b.add_paired("Ulna", "TA2:1276", "Facies anterior & medialis ulnae (FDP)", "Anterior/Medial Ulnar Shaft (FDP Origin)",
               "M. flexor digitorum profundus (proximal 3/4 broad origin)",
               ER::ArmForearm, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.26f, 0.50f, 0.74f, -0.68f, 0.0, 0.73f, 0, 1.0f, 0, 52.0f, 9.0f, 0.25f, 0.50f, 840.0f, 620.0f);
  b.add_paired("Ulna", "TA2:1277", "Facies posterior ulnae (APL, EPL, EI)", "Posterior Ulnar Shaft (Deep Extensors)",
               "M. abductor pollicis longus; M. extensor pollicis longus; M. extensor indicis",
               ER::ArmForearm, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.68f, 0.42f, 0.22f, 0.52f, 0.0, -0.85f, 0, 1.0f, 0, 48.0f, 6.5f, 0.35f, 0.54f, 460.0f, 280.0f);
  b.add_paired("Ulna", "TA2:1279", "Margo interosseus ulnae", "Interosseous Border of Ulna",
               "Membrana interossea antebrachii", ER::ArmForearm, EK::Ligament,
               EH::FibrousPeriosteal, EM::Crest,
               0.88f, 0.50f, 0.52f, 0.98f, 0.0, 0.15f, 0, 1.0f, 0, 56.0f, 4.5f, 1.05f, 0.76f, 410.0f, 840.0f);
  b.add_paired("Ulna", "TA2:1280", "Crista pronatoria ulnae", "Distal Pronator Crest of Ulna",
               "M. pronator quadratus (ulnar origin)", ER::ArmForearm, EK::MuscleOrigin,
               EH::FibrousPeriosteal, EM::Crest,
               0.42f, 0.14f, 0.84f, -0.25f, 0.0, 0.96f, 0, 1.0f, 0, 18.0f, 4.5f, 0.65f, 0.68f, 145.0f, 220.0f);
  b.add_paired("Ulna", "TA2:1283", "Processus styloideus & Fovea ulnae", "Ulnar Styloid & Fovea (TFCC / ECU)",
               "Complexus fibrocartilagineus triangularis (TFCC); Lig. collaterale carpi ulnare; Sulcus m. ECU",
               ER::ArmForearm, EK::Ligament, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.24f, 0.04f, 0.26f, -0.60f, -0.55f, -0.58f, 0, 1.0f, 0, 7.5f, 5.0f, 0.60f, 0.68f, 82.0f, 360.0f);

  // =========================================================================
  // 6. PELVIS: ILIUM, ISCHIUM & PUBIS (23 x 2 = 46 sites!)
  // =========================================================================
  b.add_paired("Pelvis", "TA2:1330", "Crista iliaca — Labium externum", "Iliac Crest Outer Lip",
               "M. obliquus externus abdominis; M. tensor fasciae latae; M. latissimus dorsi; Fascia lata",
               ER::Pelvis, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Crest,
               0.84f, 0.95f, 0.48f, 0.58f, 0.78f, 0.22f, 0.35f, 0.18f, 0.92f, 52.0f, 8.0f, 1.25f, 0.88f, 940.0f, 1450.0f);
  b.add_paired("Pelvis", "TA2:1332", "Crista iliaca — Linea intermedia", "Iliac Crest Intermediate Zone",
               "M. obliquus internus abdominis", ER::Pelvis, EK::MuscleOrigin,
               EH::FibrousPeriosteal, EM::Crest,
               0.80f, 0.98f, 0.50f, 0.18f, 0.98f, 0.10f, 0.35f, 0.18f, 0.92f, 48.0f, 6.0f, 0.85f, 0.76f, 620.0f, 860.0f);
  b.add_paired("Pelvis", "TA2:1333", "Crista iliaca — Labium internum", "Iliac Crest Inner Lip",
               "M. transversus abdominis; M. quadratus lumborum; Fascia thoracolumbalis; M. iliacus",
               ER::Pelvis, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.74f, 0.94f, 0.48f, -0.55f, 0.80f, 0.22f, 0.35f, 0.18f, 0.92f, 48.0f, 7.0f, 0.95f, 0.80f, 760.0f, 980.0f);
  b.add_paired("Pelvis", "TA2:1331", "Tuberculum iliacum", "Tubercle of Iliac Crest (IT Band)",
               "Tractus iliotibialis; M. gluteus medius aponeurosis (thickest iliac crest boss!)",
               ER::Pelvis, EK::AponeurosisFascia, EH::Fibrocartilaginous, EM::Tubercle,
               0.94f, 0.94f, 0.62f, 0.88f, 0.44f, 0.18f, 0.25f, 0.15f, 0.95f, 18.0f, 9.5f, 1.45f, 0.86f, 360.0f, 1180.0f);
  b.add_paired("Pelvis", "TA2:1334", "Spina iliaca anterior superior (ASIS)", "Anterior Superior Iliac Spine (ASIS)",
               "Lig. inguinale (Poupart); M. sartorius; M. tensor fasciae latae (anterior edge)",
               ER::Pelvis, EK::Ligament, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.94f, 0.78f, 0.88f, 0.48f, 0.20f, 0.85f, 0, 0, 0, 12.0f, 9.0f, 1.35f, 0.85f, 245.0f, 780.0f);
  b.add_paired("Pelvis", "TA2:1335", "Spina iliaca anterior inferior (AIIS)", "Anterior Inferior Iliac Spine (AIIS)",
               "M. rectus femoris (caput rectum — high-load kicking avulsion site!); Lig. iliofemorale (Y-lig)",
               ER::Pelvis, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.74f, 0.56f, 0.82f, 0.30f, -0.05f, 0.95f, 0, 0, 0, 11.5f, 8.5f, 1.40f, 0.86f, 235.0f, 1380.0f);
  b.add_paired("Pelvis", "TA2:1335r", "Sulcus supraacetabularis", "Supra-Acetabular Groove (Reflected Rectus)",
               "M. rectus femoris (caput reflexum); Capsula articularis coxae (superior)",
               ER::Pelvis, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::Sulcus,
               0.76f, 0.49f, 0.66f, 0.78f, -0.35f, 0.52f, 0.15f, -0.20f, 0.96f, 16.0f, 6.0f, -0.75f, 0.68f, 195.0f, 720.0f);
  b.add_paired("Pelvis", "TA2:1336", "Spina iliaca posterior superior (PSIS)", "Posterior Superior Iliac Spine (PSIS)",
               "Lig. sacroiliacum posterius longum; M. multifidus; M. gluteus maximus; Fascia thoracolumbalis",
               ER::Pelvis, EK::Ligament, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.42f, 0.76f, 0.08f, 0.25f, 0.20f, -0.94f, 0, 0, 0, 13.0f, 9.0f, 1.35f, 0.88f, 280.0f, 1420.0f);
  b.add_paired("Pelvis", "TA2:1337", "Spina iliaca posterior inferior (PIIS)", "Posterior Inferior Iliac Spine (PIIS)",
               "Lig. sacrotuberosum (iliac band); Lig. sacroiliacum posterius",
               ER::Pelvis, EK::Ligament, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.40f, 0.58f, 0.14f, 0.20f, -0.30f, -0.93f, 0, 0, 0, 9.5f, 7.0f, 1.05f, 0.80f, 160.0f, 940.0f);
  b.add_paired("Pelvis", "TA2:1339", "Linea glutea anterior", "Anterior Gluteal Line (Gluteus Medius/Minimus)",
               "Boundary crest separating M. gluteus medius (above) & M. gluteus minimus (below)",
               ER::Pelvis, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.76f, 0.72f, 0.52f, 0.88f, -0.15f, -0.45f, 0.45f, -0.42f, 0.78f, 44.0f, 5.0f, 0.68f, 0.72f, 520.0f, 1650.0f);
  b.add_paired("Pelvis", "TA2:1340", "Linea glutea posterior", "Posterior Gluteal Line (Gluteus Maximus)",
               "M. gluteus maximus (iliac wing posterior crest origin!)",
               ER::Pelvis, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.54f, 0.76f, 0.20f, 0.72f, 0.05f, -0.69f, 0.25f, 0.94f, -0.22f, 32.0f, 5.5f, 0.78f, 0.78f, 440.0f, 1920.0f);
  b.add_paired("Pelvis", "TA2:1341", "Linea glutea inferior", "Inferior Gluteal Line",
               "Inferior margin of M. gluteus minimus & reflected rectus femoris",
               ER::Pelvis, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.72f, 0.58f, 0.54f, 0.88f, -0.20f, -0.42f, 0.35f, -0.25f, 0.90f, 32.0f, 4.8f, 0.55f, 0.65f, 340.0f, 840.0f);
  b.add_paired("Pelvis", "TA2:1342", "Fossa iliaca", "Iliac Fossa (Iliacus Origin)",
               "M. iliacus (broad smooth concave internal bowl of ilium!)",
               ER::Pelvis, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Fossa,
               0.72f, 0.74f, 0.58f, -0.78f, 0.32f, 0.54f, 0.30f, 0.45f, 0.84f, 42.0f, 26.0f, -0.65f, 0.42f, 3200.0f, 1180.0f);
  b.add_paired("Pelvis", "TA2:1345", "Tuberositas iliaca", "Iliac Tuberosity (Interosseous SI Ligament)",
               "Ligg. sacroiliaca interossea (massive craggy bone-to-bone weight-bearing syndesmosis!)",
               ER::Pelvis, EK::Ligament, EH::Fibrocartilaginous, EM::Tuberosity,
               0.42f, 0.74f, 0.22f, -0.82f, 0.15f, -0.55f, 0.20f, 0.88f, 0.42f, 24.0f, 14.0f, 1.55f, 0.96f, 840.0f, 2850.0f);
  b.add_paired("Pelvis", "TA2:1350", "Spina ischiadica", "Ischial Spine (Sacrospinous Lig & Pelvic Floor)",
               "Lig. sacrospinosum; M. gemellus superior; M. coccygeus; M. levator ani (arcus tendineus)",
               ER::Pelvis, EK::Ligament, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.36f, 0.38f, 0.30f, -0.75f, 0.10f, -0.65f, 0, 0, 0, 10.0f, 7.0f, 0.85f, 0.80f, 145.0f, 780.0f);
  b.add_paired("Pelvis", "TA2:1352a", "Tuber ischiadicum — Area superolateralis", "Ischial Tuberosity (Semimembranosus)",
               "M. semimembranosus (proximal hamstring tendon footprint!)",
               ER::Pelvis, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::Tuberosity,
               0.54f, 0.16f, 0.32f, 0.48f, -0.48f, -0.73f, 0.35f, 0.88f, 0.32f, 16.0f, 11.0f, 0.95f, 0.90f, 360.0f, 2250.0f);
  b.add_paired("Pelvis", "TA2:1352b", "Tuber ischiadicum — Area superomedialis", "Ischial Tuberosity (Conjoint Hamstrings)",
               "M. biceps femoris (caput longum); M. semitendinosus",
               ER::Pelvis, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::Tuberosity,
               0.42f, 0.14f, 0.30f, -0.25f, -0.52f, -0.82f, 0.35f, 0.85f, 0.38f, 16.0f, 11.0f, 0.95f, 0.90f, 380.0f, 2400.0f);
  b.add_paired("Pelvis", "TA2:1352c", "Tuber ischiadicum — Area inferior", "Ischial Tuberosity Lower (Adductor Magnus & ST Lig)",
               "M. adductor magnus (ischiocondylar hamstring part); Lig. sacrotuberosum; M. quadratus femoris",
               ER::Pelvis, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::Tuberosity,
               0.46f, 0.06f, 0.42f, 0.10f, -0.94f, -0.32f, 0.40f, 0.25f, 0.88f, 18.0f, 11.0f, 0.90f, 0.88f, 440.0f, 1980.0f);
  b.add_paired("Pelvis", "TA2:1351", "Incisura ischiadica minor (Obturator Pulley)", "Lesser Sciatic Notch (Obturator Internus)",
               "Tendo m. obturatorii interni (fibrocartilage pulley); M. gemellus inferior",
               ER::Pelvis, EK::TendonGroove, EH::OsteofibrousGroove, EM::Sulcus,
               0.42f, 0.26f, 0.28f, 0.25f, 0.10f, -0.96f, 0.40f, 0.88f, 0.25f, 12.0f, 6.0f, -0.65f, 0.42f, 145.0f, 520.0f);
  b.add_paired("Pelvis", "TA2:1356", "Tuberculum pubicum", "Pubic Tubercle (Inguinal Ligament)",
               "Lig. inguinale (medial anchor); M. rectus abdominis (lateral slip); M. cremaster",
               ER::Pelvis, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
               0.18f, 0.26f, 0.92f, 0.08f, 0.45f, 0.88f, 0, 0, 0, 9.0f, 7.0f, 0.85f, 0.78f, 130.0f, 640.0f);
  b.add_paired("Pelvis", "TA2:1357", "Crista pubica", "Pubic Crest (Rectus Abdominis & Pyramidalis)",
               "M. rectus abdominis (principal inferior anchor!); M. pyramidalis; Conjoint tendon",
               ER::Pelvis, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Crest,
               0.10f, 0.27f, 0.94f, -0.10f, 0.78f, 0.62f, 0.95f, -0.12f, -0.28f, 14.0f, 6.0f, 0.85f, 0.76f, 190.0f, 1180.0f);
  b.add_paired("Pelvis", "TA2:1358", "Pecten ossis pubis (Pectineal Line)", "Pectineal Line (Cooper's Lig & Pectineus)",
               "Lig. pectineale (Cooper); M. pectineus; Lig. lacunare (Gimbernat); M. psoas minor",
               ER::Pelvis, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.36f, 0.34f, 0.78f, 0.15f, 0.85f, 0.50f, 0.76f, 0.38f, -0.52f, 24.0f, 5.0f, 1.05f, 0.78f, 220.0f, 680.0f);
  b.add_paired("Pelvis", "TA2:1361", "Ramus inferior ossis pubis & Corpus", "Anterior Pubic Body & Inferior Ramus (Adductors)",
               "M. adductor longus; M. adductor brevis; M. gracilis; M. obturatorius externus; Crus clitoridis/penis",
               ER::Pelvis, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::Crest,
               0.24f, 0.14f, 0.76f, 0.15f, -0.45f, 0.88f, 0.62f, -0.58f, -0.52f, 26.0f, 8.5f, 0.70f, 0.80f, 480.0f, 1450.0f);
}

}  // namespace entheses_detail

}  // namespace bs::anatomy
