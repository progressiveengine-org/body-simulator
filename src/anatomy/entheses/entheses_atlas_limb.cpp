// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Canonical TA2 enthesis atlas sections 7-9 (thigh/leg, hand, foot) plus the lookups.
 *
 * Verbatim slice of `src/anatomy/skeleton_entheses.cpp` (atlas fragment 7-9 and the per-bone lookup tables).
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

/// Appends canonical atlas sections 7-9 (thigh/leg, hand and foot) to `b`.
void append_atlas_limb_sites(AtlasBuilder& b) {
  // =========================================================================
  // 7. THIGH & LEG: FEMUR, PATELLA, TIBIA & FIBULA (52 x 2 = 104 sites!)
  // =========================================================================
  // Femur_L / Femur_R (24 x 2 = 48)
  b.add_paired("Femur", "TA2:1365", "Fovea capitis femoris", "Fovea Capitis (Ligamentum Teres)",
               "Lig. capitis femoris (ligamentum teres — foveal artery & hip micro-stabilizer)",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::Fossa,
               0.08f, 0.96f, 0.44f, -0.94f, -0.25f, -0.22f, 0, 0, 0, 7.5f, 6.5f, -0.95f, 0.55f, 115.0f, 340.0f);
  b.add_paired("Femur", "TA2:1367a", "Trochanter major — Apex (Piriformis)", "Greater Trochanter Apex (Piriformis)",
               "M. piriformis (superior medial trochanteric apex insertion)",
               ER::ThighLeg, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.82f, 0.94f, 0.42f, 0.25f, 0.94f, -0.22f, 0, 0, 0, 10.0f, 8.0f, 0.85f, 0.80f, 155.0f, 620.0f);
  b.add_paired("Femur", "TA2:1367b", "Trochanter major — Facies anterior (Gluteus Minimus)", "Greater Trochanter Anterior Facet",
               "M. gluteus minimus (anterior trochanteric facet + hip capsule!)",
               ER::ThighLeg, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tuberosity,
               0.86f, 0.91f, 0.72f, 0.52f, 0.08f, 0.85f, 0.30f, 0.92f, 0.22f, 14.0f, 9.5f, 1.05f, 0.84f, 260.0f, 980.0f);
  b.add_paired("Femur", "TA2:1367c", "Trochanter major — Facies lateralis (Gluteus Medius)", "Greater Trochanter Lateral Facet",
               "M. gluteus medius (superoposterior & lateral oblique ridge — primary single-leg stance stabilizer!)",
               ER::ThighLeg, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Crest,
               0.94f, 0.91f, 0.44f, 0.96f, 0.12f, -0.25f, 0.08f, 0.72f, -0.68f, 18.0f, 10.5f, 1.35f, 0.90f, 440.0f, 2450.0f);
  b.add_paired("Femur", "TA2:1368", "Fossa trochanterica", "Trochanteric Fossa (Short External Rotators)",
               "M. obturatorius externus (deepest floor); M. obturatorius internus; Mm. gemelli sup./inf.",
               ER::ThighLeg, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Fossa,
               0.68f, 0.91f, 0.24f, -0.68f, 0.10f, -0.72f, 0, 1.0f, 0, 11.0f, 7.5f, -1.25f, 0.72f, 195.0f, 680.0f);
  b.add_paired("Femur", "TA2:1372", "Tuberculum quadratum (Crista intertrochanterica)", "Quadrate Tubercle (Quadratus Femoris)",
               "M. quadratus femoris (mid-intertrochanteric crest boss!)",
               ER::ThighLeg, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Tubercle,
               0.66f, 0.87f, 0.14f, 0.20f, 0.0, -0.98f, 0.55f, 0.82f, 0.12f, 11.0f, 7.5f, 1.25f, 0.84f, 175.0f, 460.0f);
  b.add_paired("Femur", "TA2:1370", "Linea intertrochanterica", "Intertrochanteric Line (Iliofemoral Y-Lig)",
               "Lig. iliofemorale (Bigelow — strongest ligament in human body!); M. vastus lateralis & medialis",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::Crest,
               0.58f, 0.88f, 0.84f, 0.15f, 0.05f, 0.98f, 0.72f, 0.68f, 0.12f, 28.0f, 7.0f, 1.15f, 0.86f, 420.0f, 3200.0f);
  b.add_paired("Femur", "TA2:1369", "Trochanter minor femoris", "Lesser Trochanter (Iliopsoas Insertion)",
               "M. iliopsoas (M. psoas major & M. iliacus — primary high-load hip flexor!)",
               ER::ThighLeg, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.34f, 0.82f, 0.24f, -0.78f, 0.10f, -0.62f, 0, 0, 0, 13.0f, 10.5f, 1.35f, 0.90f, 340.0f, 1950.0f);
  b.add_paired("Femur", "TA2:1376", "Tuberositas glutea femoris", "Gluteal Tuberosity (Gluteus Maximus)",
               "M. gluteus maximus (deep lower fibers — rugged posterolateral third-trochanter ridge!)",
               ER::ThighLeg, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Tuberosity,
               0.74f, 0.74f, 0.22f, 0.56f, 0.0, -0.82f, 0.22f, 0.97f, 0.08f, 36.0f, 9.5f, 0.95f, 0.94f, 680.0f, 2650.0f);
  b.add_paired("Femur", "TA2:1377", "Linea pectinea femoris", "Pectineal Line of Femur",
               "M. pectineus (oblique ridge descending from lesser trochanter toward linea aspera)",
               ER::ThighLeg, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Line,
               0.44f, 0.75f, 0.22f, -0.32f, 0.0, -0.94f, -0.28f, 0.95f, 0.08f, 26.0f, 5.0f, 0.85f, 0.76f, 240.0f, 540.0f);
  b.add_paired("Femur", "TA2:1374", "Linea aspera — Labium laterale", "Linea Aspera Lateral Lip",
               "M. vastus lateralis; M. biceps femoris (caput breve); M. gluteus maximus; Septum intermusculare laterale",
               ER::ThighLeg, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.60f, 0.50f, 0.20f, 0.42f, 0.0, -0.90f, 0.06f, 0.99f, 0.04f, 88.0f, 6.5f, 0.75f, 0.92f, 1150.0f, 2400.0f);
  b.add_paired("Femur", "TA2:1375", "Linea aspera — Labium mediale", "Linea Aspera Medial Lip",
               "M. vastus medialis; M. adductor longus; M. adductor brevis; M. adductor magnus",
               ER::ThighLeg, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Crest,
               0.46f, 0.50f, 0.20f, -0.42f, 0.0, -0.90f, -0.05f, 0.99f, 0.04f, 88.0f, 6.5f, 0.75f, 0.92f, 1180.0f, 2350.0f);
  b.add_paired("Femur", "TA2:1373", "Facies anterior & lateralis (Vastus Intermedius)", "Anterior Femoral Shaft (Vastus Intermedius)",
               "M. vastus intermedius (upper 2/3 broad anterior/lateral shaft)",
               ER::ThighLeg, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.56f, 0.52f, 0.84f, 0.25f, 0.0, 0.96f, 0, 1.0f, 0, 82.0f, 16.0f, 0.15f, 0.42f, 2800.0f, 1850.0f);
  b.add_paired("Femur", "TA2:1378", "Linea supracondylaris lateralis", "Lateral Supracondylar Line",
               "M. plantaris; M. gastrocnemius (caput laterale); M. biceps femoris (short head); Lateral septum",
               ER::ThighLeg, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.76f, 0.22f, 0.24f, 0.58f, 0.0, -0.81f, 0.30f, -0.95f, 0.06f, 44.0f, 6.0f, 0.85f, 0.82f, 460.0f, 920.0f);
  b.add_paired("Femur", "TA2:1379", "Linea supracondylaris medialis", "Medial Supracondylar Line (Adductor Hiatus)",
               "M. adductor magnus aponeurosis (interrupted by femoral artery adductor hiatus)",
               ER::ThighLeg, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Crest,
               0.26f, 0.22f, 0.26f, -0.58f, 0.0, -0.81f, -0.28f, -0.95f, 0.06f, 42.0f, 6.0f, 0.80f, 0.80f, 420.0f, 880.0f);
  b.add_paired("Femur", "TA2:1383", "Tuberculum adductorium femoris", "Adductor Tubercle (Adductor Magnus)",
               "M. adductor magnus (vertical hamstring tendon insertion — sharp medial boss!)",
               ER::ThighLeg, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.14f, 0.12f, 0.36f, -0.76f, 0.45f, -0.46f, 0, 0, 0, 9.5f, 8.0f, 0.85f, 0.84f, 165.0f, 1120.0f);
  b.add_paired("Femur", "TA2:1382", "Epicondylus medialis femoris", "Medial Femoral Epicondyle (sMCL & MPFL)",
               "Lig. collaterale tibiale (superficial MCL); Lig. patellofemorale mediale (MPFL)",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.08f, 0.09f, 0.48f, -0.96f, 0.0, 0.25f, 0, 0, 0, 11.5f, 10.0f, 0.75f, 0.82f, 240.0f, 920.0f);
  b.add_paired("Femur", "TA2:1385", "Epicondylus lateralis femoris", "Lateral Femoral Epicondyle (LCL & Gastroc)",
               "Lig. collaterale fibulare (LCL); M. gastrocnemius (caput laterale)",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.92f, 0.09f, 0.44f, 0.96f, 0.0, -0.22f, 0, 0, 0, 11.0f, 9.5f, 0.75f, 0.82f, 220.0f, 780.0f);
  b.add_paired("Femur", "TA2:1386", "Sulcus popliteus femoris", "Popliteal Groove (Popliteus Tendon)",
               "Tendo m. poplitei (intracapsular oblique groove inferior to lateral epicondyle!)",
               ER::ThighLeg, EK::TendonGroove, EH::OsteofibrousGroove, EM::Sulcus,
               0.90f, 0.06f, 0.36f, 0.92f, -0.20f, -0.32f, 0.12f, 0.52f, 0.84f, 14.0f, 5.5f, -0.65f, 0.52f, 145.0f, 420.0f);
  b.add_paired("Femur", "TA2:1388a", "Fossa intercondylaris — Paries lateralis (ACL)", "ACL Femoral Footprint (Resident's Ridge)",
               "Lig. cruciatum anterius (ACL AM & PL bundles — posteromedial lateral condyle wall!)",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::Fossa,
               0.62f, 0.07f, 0.26f, -0.82f, -0.25f, 0.50f, 0, 0, 0, 9.5f, 7.0f, 0.0f, 0.75f, 155.0f, 2160.0f);
  b.add_paired("Femur", "TA2:1388b", "Fossa intercondylaris — Paries medialis (PCL)", "PCL Femoral Footprint",
               "Lig. cruciatum posterius (PCL AL & PM bundles — anterolateral medial condyle wall!)",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::Fossa,
               0.38f, 0.07f, 0.34f, 0.82f, -0.25f, 0.50f, 0, 0, 0, 10.5f, 7.5f, 0.0f, 0.75f, 195.0f, 2650.0f);
  b.add_paired("Femur", "TA2:1381g", "Tuberculum gastrocnemii mediale", "Medial Gastrocnemius Supracondylar Tubercle",
               "M. gastrocnemius (caput mediale — rough posteromedial boss above condyle!)",
               ER::ThighLeg, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::Tuberosity,
               0.26f, 0.13f, 0.22f, -0.28f, 0.10f, -0.95f, 0, 0, 0, 12.0f, 9.0f, 1.15f, 0.84f, 260.0f, 1480.0f);
  b.add_paired("Femur", "TA2:1380a", "Facies anterior distalis (Articularis Genus)", "Suprapatellar Shaft (Articularis Genus)",
               "M. articularis genus (retracts suprapatellar bursa during knee extension)",
               ER::ThighLeg, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.50f, 0.18f, 0.84f, 0.0, 0.0, 0.99f, 1.0f, 0, 0, 16.0f, 8.0f, 0.15f, 0.40f, 220.0f, 140.0f);
  b.add_paired("Femur", "TA2:1371", "Crista intertrochanterica — Capsula posterior", "Posterior Intertrochanteric Crest",
               "Thick posterior buttress connecting greater & lesser trochanters",
               ER::ThighLeg, EK::JointCapsule, EH::FibrousPeriosteal, EM::Crest,
               0.58f, 0.86f, 0.18f, 0.15f, 0.05f, -0.98f, 0.65f, 0.75f, 0.08f, 26.0f, 6.5f, 0.95f, 0.76f, 340.0f, 1100.0f);

  // Patella_L / Patella_R (4 x 2 = 8)
  b.add_paired("Patella", "TA2:1391", "Basis patellae (Quadriceps Tendon)", "Patellar Base (Quadriceps Insertion)",
               "Tendo m. quadricipitis femoris (rectus femoris, vastus intermedius, lateralis & medialis)",
               ER::ThighLeg, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Crest,
               0.50f, 0.94f, 0.62f, 0.0, 0.92f, 0.38f, 1.0f, 0, 0, 16.0f, 7.5f, 0.75f, 0.84f, 340.0f, 5200.0f);
  b.add_paired("Patella", "TA2:1392", "Apex patellae (Patellar Ligament)", "Patellar Apex (Patellar Ligament Origin)",
               "Lig. patellae (rough inferior non-articular beak — jumper's knee site!)",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.50f, 0.08f, 0.52f, 0.0, -0.92f, 0.38f, 0, 0, 0, 11.0f, 7.5f, 0.75f, 0.86f, 220.0f, 4800.0f);
  b.add_paired("Patella", "TA2:1393m", "Margo medialis patellae (MPFL & VMO)", "Medial Patellar Margin (MPFL & VMO)",
               "Lig. patellofemorale mediale (MPFL); M. vastus medialis obliquus (VMO); Medial retinaculum",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::Crest,
               0.08f, 0.60f, 0.56f, -0.92f, 0.25f, 0.28f, 0, 1.0f, 0, 13.0f, 5.5f, 0.40f, 0.72f, 165.0f, 780.0f);
  b.add_paired("Patella", "TA2:1393l", "Margo lateralis patellae (Lateral Retinaculum)", "Lateral Patellar Margin",
               "Retinaculum patellae laterale; Tractus iliotibialis; M. vastus lateralis",
               ER::ThighLeg, EK::Ligament, EH::FibrousPeriosteal, EM::Crest,
               0.92f, 0.60f, 0.56f, 0.92f, 0.25f, 0.28f, 0, 1.0f, 0, 13.0f, 5.5f, 0.40f, 0.70f, 165.0f, 680.0f);

  // Tibia_L / Tibia_R (16 x 2 = 32)
  b.add_paired("Tibia", "TA2:1407", "Tuberositas tibiae", "Tibial Tuberosity (Patellar Tendon)",
               "Lig. patellae (massive fibrocartilaginous apophysis — Osgood-Schlatter / extensor chain!)",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::Tuberosity,
               0.54f, 0.84f, 0.94f, 0.12f, -0.05f, 0.99f, 0, 1.0f, 0, 18.0f, 11.0f, 0.95f, 0.92f, 440.0f, 5400.0f);
  b.add_paired("Tibia", "TA2:1401g", "Tuberculum tractus iliotibialis (Gerdy's)", "Gerdy's Tubercle (Iliotibial Tract)",
               "Tractus iliotibialis (IT band — anterolateral tibial plateau stabilizer!)",
               ER::ThighLeg, EK::AponeurosisFascia, EH::Fibrocartilaginous, EM::Tubercle,
               0.86f, 0.90f, 0.80f, 0.72f, 0.08f, 0.68f, 0, 0, 0, 11.0f, 9.0f, 0.90f, 0.86f, 210.0f, 1180.0f);
  b.add_paired("Tibia", "TA2:1405a", "Area intercondylaris anterior (ACL)", "Anterior Intercondylar Area (ACL & Menisci)",
               "Lig. cruciatum anterius (ACL tibial footprint); Anterior horns of medial & lateral menisci",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::Fossa,
               0.48f, 0.98f, 0.66f, 0.0, 0.98f, 0.18f, 0, 0, 0, 11.0f, 8.5f, 0.0f, 0.74f, 190.0f, 2160.0f);
  b.add_paired("Tibia", "TA2:1406", "Area intercondylaris posterior (PCL)", "Posterior Intercondylar Area (PCL)",
               "Lig. cruciatum posterius (PCL tibial shelf); Posterior roots of medial & lateral menisci",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::Fossa,
               0.48f, 0.94f, 0.14f, 0.0, 0.45f, -0.89f, 0, 0, 0, 11.0f, 9.0f, -0.55f, 0.76f, 210.0f, 2650.0f);
  b.add_paired("Tibia", "TA2:1400s", "Sulcus m. semimembranosi (Condylus medialis)", "Posteromedial Tibial Groove (Semimembranosus)",
               "M. semimembranosus (direct arm & oblique popliteal ligament expansion!)",
               ER::ThighLeg, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Sulcus,
               0.14f, 0.92f, 0.28f, -0.78f, -0.10f, -0.62f, 0.45f, -0.20f, 0.86f, 14.0f, 6.0f, -0.85f, 0.68f, 185.0f, 1150.0f);
  b.add_paired("Tibia", "TA2:1409p", "Pes anserinus (Proximal Medial Tibia)", "Pes Anserinus Insertion (Goose's Foot)",
               "M. sartorius; M. gracilis; M. semitendinosus (conjoint anteromedial tibial aponeurosis!)",
               ER::ThighLeg, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Tuberosity,
               0.24f, 0.80f, 0.74f, -0.86f, 0.0, 0.50f, 0, 1.0f, 0, 22.0f, 10.5f, 0.80f, 0.84f, 440.0f, 1120.0f);
  b.add_paired("Tibia", "TA2:1409m", "Insertio ligamenti collateralis tibialis", "Distal sMCL Tibial Insertion",
               "Lig. collaterale tibiale (superficial MCL — 6 cm below joint line posterior to pes anserinus)",
               ER::ThighLeg, EK::Ligament, EH::FibrousPeriosteal, EM::Line,
               0.22f, 0.78f, 0.44f, -0.96f, 0.0, -0.25f, 0, 1.0f, 0, 20.0f, 7.0f, 0.55f, 0.72f, 240.0f, 920.0f);
  b.add_paired("Tibia", "TA2:1413", "Linea musculi solei", "Soleal Line (Posterior Tibial Oblique Crest)",
               "M. soleus (fibrous arch & tibial origin); M. popliteus (insertion triangle above); Fascia poplitea",
               ER::ThighLeg, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.48f, 0.76f, 0.20f, -0.18f, 0.0, -0.98f, 0.56f, 0.82f, 0.08f, 42.0f, 6.5f, 0.95f, 0.86f, 480.0f, 1950.0f);
  b.add_paired("Tibia", "TA2:1414", "Margo anterior tibiae (Shin Crest)", "Anterior Tibial Crest",
               "Fascia cruris (sharp subcutaneous anterior shin ridge!)",
               ER::ThighLeg, EK::AponeurosisFascia, EH::FibrousPeriosteal, EM::Crest,
               0.52f, 0.52f, 0.88f, 0.12f, 0.0, 0.99f, 0, 1.0f, 0, 96.0f, 5.5f, 0.65f, 0.72f, 880.0f, 640.0f);
  b.add_paired("Tibia", "TA2:1410", "Facies lateralis tibiae (Tibialis Anterior)", "Lateral Tibial Shaft (Tibialis Anterior)",
               "M. tibialis anterior (proximal 2/3 concave lateral surface + interosseous membrane)",
               ER::ThighLeg, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Fossa,
               0.74f, 0.58f, 0.60f, 0.88f, 0.0, 0.46f, 0, 1.0f, 0, 74.0f, 12.0f, -0.45f, 0.52f, 1450.0f, 920.0f);
  b.add_paired("Tibia", "TA2:1412a", "Facies posterior medialis (FDL Origin)", "Posterior Medial Shaft (FDL)",
               "M. flexor digitorum longus (medial to vertical tibial line below soleal line)",
               ER::ThighLeg, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.36f, 0.46f, 0.22f, -0.45f, 0.0, -0.89f, 0, 1.0f, 0, 56.0f, 8.0f, 0.30f, 0.56f, 680.0f, 520.0f);
  b.add_paired("Tibia", "TA2:1412b", "Facies posterior lateralis (Tibialis Posterior)", "Posterior Lateral Shaft (Tibialis Posterior)",
               "M. tibialis posterior (deep posterior compartment arch-supporter!)",
               ER::ThighLeg, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.64f, 0.52f, 0.22f, 0.45f, 0.0, -0.89f, 0, 1.0f, 0, 62.0f, 8.5f, 0.35f, 0.58f, 760.0f, 1180.0f);
  b.add_paired("Tibia", "TA2:1416", "Margo interosseus tibiae", "Interosseous Border of Tibia",
               "Membrana interossea cruris (tibiofibular load-sharing membrane)",
               ER::ThighLeg, EK::Ligament, EH::FibrousPeriosteal, EM::Crest,
               0.82f, 0.50f, 0.44f, 0.96f, 0.0, -0.25f, 0, 1.0f, 0, 88.0f, 4.5f, 0.95f, 0.78f, 640.0f, 1120.0f);
  b.add_paired("Tibia", "TA2:1419", "Malleolus medialis — Colliculi (Deltoid Lig)", "Medial Malleolus (Deltoid Ligament)",
               "Lig. mediale / deltoideum (tibiotalar, tibionavicular & tibiocalcaneal bands); Flexor retinaculum",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.14f, 0.04f, 0.48f, -0.86f, -0.48f, 0.12f, 0, 0, 0, 11.0f, 7.5f, 0.75f, 0.80f, 210.0f, 1450.0f);
  b.add_paired("Tibia", "TA2:1420", "Sulcus malleolaris tibiae", "Posterior Medial Malleolar Groove",
               "Tendo m. tibialis posterioris & m. FDL (retromalleolar fibrocartilage pulley!)",
               ER::ThighLeg, EK::TendonGroove, EH::OsteofibrousGroove, EM::Sulcus,
               0.24f, 0.07f, 0.16f, -0.35f, -0.10f, -0.93f, 0.18f, 0.98f, 0.08f, 14.0f, 5.5f, -0.85f, 0.44f, 145.0f, 840.0f);
  b.add_paired("Tibia", "TA2:1422", "Incisura fibularis tibiae (Syndesmosis)", "Distal Tibiofibular Syndesmosis (Chaput/Volkmann)",
               "Lig. tibiofibulare anterius (AITFL / Chaput tubercle) & posterius (PITFL / Volkmann)",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
               0.88f, 0.07f, 0.62f, 0.86f, -0.15f, 0.48f, 0, 1.0f, 0, 13.0f, 7.5f, 0.85f, 0.82f, 230.0f, 1380.0f);

  // Fibula_L / Fibula_R (8 x 2 = 16)
  b.add_paired("Fibula", "TA2:1427", "Apex capitis fibulae (Fibular Styloid)", "Fibular Styloid Process (Biceps Femoris & LCL)",
               "M. biceps femoris (conjoint insertion!); Lig. collaterale fibulare (LCL); Lig. popliteum arcuatum",
               ER::ThighLeg, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.62f, 0.97f, 0.34f, 0.52f, 0.72f, -0.45f, 0, 0, 0, 10.0f, 7.5f, 0.85f, 0.86f, 195.0f, 1350.0f);
  b.add_paired("Fibula", "TA2:1430a", "Caput & Facies lateralis proximalis (Fibularis Longus)", "Proximal Lateral Fibula (Fibularis Longus)",
               "M. fibularis longus (upper 2/3 lateral shaft); M. soleus (upper posterior head/neck)",
               ER::ThighLeg, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.84f, 0.76f, 0.46f, 0.94f, 0.0, -0.32f, 0, 1.0f, 0, 62.0f, 7.0f, 0.45f, 0.64f, 680.0f, 940.0f);
  b.add_paired("Fibula", "TA2:1430b", "Facies lateralis distalis (Fibularis Brevis)", "Distal Lateral Fibula (Fibularis Brevis)",
               "M. fibularis brevis (lower 2/3 lateral fibular surface)",
               ER::ThighLeg, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.84f, 0.38f, 0.52f, 0.94f, 0.0, 0.32f, 0, 1.0f, 0, 56.0f, 6.5f, 0.35f, 0.58f, 540.0f, 620.0f);
  b.add_paired("Fibula", "TA2:1431", "Facies medialis fibulae (EDL, EHL, Fibularis Tertius)", "Anterior Medial Fibula (Dorsiflexors)",
               "M. extensor digitorum longus; M. extensor hallucis longus; M. fibularis tertius",
               ER::ThighLeg, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.26f, 0.52f, 0.78f, -0.68f, 0.0, 0.73f, 0, 1.0f, 0, 74.0f, 5.5f, 0.30f, 0.52f, 580.0f, 440.0f);
  b.add_paired("Fibula", "TA2:1432", "Facies posterior fibulae (FHL & Tibialis Post.)", "Posterior Fibular Shaft (FHL)",
               "M. flexor hallucis longus (lower 2/3 posterior shaft); M. tibialis posterior (medial crest)",
               ER::ThighLeg, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.42f, 0.44f, 0.18f, -0.25f, 0.0, -0.96f, 0, 1.0f, 0, 68.0f, 6.0f, 0.55f, 0.64f, 640.0f, 820.0f);
  b.add_paired("Fibula", "TA2:1433", "Margo interosseus fibulae", "Interosseous Crest of Fibula",
               "Membrana interossea cruris", ER::ThighLeg, EK::Ligament,
               EH::FibrousPeriosteal, EM::Crest,
               0.18f, 0.52f, 0.54f, -0.96f, 0.0, 0.25f, 0, 1.0f, 0, 82.0f, 4.0f, 0.80f, 0.74f, 480.0f, 840.0f);
  b.add_paired("Fibula", "TA2:1439", "Fossa malleoli lateralis (ATFL/CFL/PTFL)", "Lateral Malleolar Fossa (Ankle Ligaments)",
               "Lig. talofibulare posterius (PTFL — fossa); Lig. talofibulare anterius (ATFL); Lig. calcaneofibulare (CFL)",
               ER::ThighLeg, EK::Ligament, EH::Fibrocartilaginous, EM::Fossa,
               0.36f, 0.04f, 0.34f, -0.62f, -0.45f, -0.64f, 0, 0, 0, 10.0f, 7.0f, -0.75f, 0.80f, 185.0f, 1280.0f);
  b.add_paired("Fibula", "TA2:1440", "Sulcus malleolaris fibulae (Peroneal Groove)", "Retromalleolar Fibular Tendon Groove",
               "Tendines mm. fibularium longi & brevis; Retinaculum mm. fibularium superius",
               ER::ThighLeg, EK::TendonGroove, EH::OsteofibrousGroove, EM::Sulcus,
               0.62f, 0.07f, 0.16f, 0.35f, -0.10f, -0.93f, 0.08f, 0.99f, 0.08f, 14.0f, 5.0f, -0.75f, 0.44f, 130.0f, 680.0f);

  // =========================================================================
  // 8. HAND: 8 CARPALS, 5 METACARPALS & PHALANGES (34 x 2 = 68 sites!)
  // =========================================================================
  b.add_paired("HandScaphoid", "TA2:1289", "Tuberculum ossis scaphoidei", "Scaphoid Tubercle",
               "Retinaculum musculorum flexorum (transverse carpal lig); M. abductor pollicis brevis; RCL",
               ER::Hand, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
               0.75f, 0.32f, 0.86f, 0.45f, -0.25f, 0.85f, 0, 0, 0, 5.5f, 4.5f, 0.50f, 0.65f, 48.0f, 220.0f);
  b.add_paired("HandTrapezium", "TA2:1294", "Tuberculum ossis trapezii (Ridge)", "Trapezium Ridge (Thenar & Carpal Tunnel)",
               "Retinaculum flexorum; M. opponens pollicis; M. flexor pollicis brevis; M. abductor pollicis brevis; FCR groove",
               ER::Hand, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::Crest,
               0.78f, 0.46f, 0.88f, 0.42f, 0.0, 0.90f, 0, 1.0f, 0, 6.5f, 4.0f, 0.55f, 0.68f, 58.0f, 240.0f);
  b.add_paired("HandPisiform", "TA2:1292", "Os pisiforme (FCU Sesamoid Anchor)", "Pisiform Bone (FCU & ADM Anchor)",
               "M. flexor carpi ulnaris (primary insertion!); M. abductor digiti minimi; Retinaculum flexorum; Ligg. pisohamatum/pisometacarpale",
               ER::Hand, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tuberosity,
               0.24f, 0.50f, 0.88f, -0.35f, 0.0, 0.93f, 0, 0, 0, 6.0f, 5.0f, 0.40f, 0.72f, 65.0f, 380.0f);
  b.add_paired("HandHamata", "TA2:1298", "Hamulus ossis hamati", "Hook of Hamate (Guyon's Canal)",
               "Retinaculum flexorum; M. flexor digiti minimi brevis; M. opponens digiti minimi; Lig. pisohamatum",
               ER::Hand, EK::Ligament, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.35f, 0.36f, 0.90f, -0.25f, -0.15f, 0.95f, 0, 0, 0, 6.0f, 4.5f, 0.50f, 0.70f, 52.0f, 260.0f);
  b.add_paired("HandTriquetrum", "TA2:1291", "Os triquetrum — Crista ulnaris", "Triquetrum Ulnar Ligament Facet",
               "Lig. collaterale carpi ulnare; TFCC ulnar disc; Lig. radiocarpale dorsale",
               ER::Hand, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
               0.25f, 0.58f, 0.28f, -0.68f, 0.35f, -0.64f, 0, 0, 0, 5.0f, 4.0f, 0.0f, 0.52f, 42.0f, 240.0f);
  b.add_paired("HandCapitatum", "TA2:1296", "Os capitatum — Facies palmaris", "Capitate Palmar Origin (Adductor Pollicis)",
               "M. adductor pollicis (caput obliquum); Lig. carpi radiatum (central keystone!)",
               ER::Hand, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Tuberosity,
               0.50f, 0.44f, 0.88f, 0.0, -0.10f, 0.99f, 0, 0, 0, 6.5f, 5.5f, 0.35f, 0.60f, 68.0f, 310.0f);
  b.add_paired("HandLuna", "TA2:1290", "Os lunatum — Margines SL/LT", "Lunate Scapholunate/Lunotriquetral Anchors",
               "Lig. scapholunatum interosseum (SLIL); Lig. lunotriquetrum; Lig. radiolunatum",
               ER::Hand, EK::Ligament, EH::Fibrocartilaginous, EM::Crest,
               0.50f, 0.65f, 0.50f, 0.0, 0.70f, 0.70f, 1.0f, 0, 0, 5.5f, 4.0f, 0.0f, 0.48f, 46.0f, 320.0f);
  b.add_paired("HandTrapezoideum", "TA2:1295", "Os trapezoideum — Facies palmaris", "Trapezoid Palmar Anchor (FPB)",
               "M. flexor pollicis brevis (caput profundum); Lig. trapeziotrapezoideum",
               ER::Hand, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Tubercle,
               0.50f, 0.46f, 0.88f, 0.0, 0.0, 0.99f, 0, 0, 0, 4.5f, 4.0f, 0.0f, 0.45f, 35.0f, 140.0f);

  // Metacarpals 1..5 (10 x 2 = 20)
  b.add_paired("HandMeta1", "TA2:1303a", "Basis ossis metacarpi I — Tuberculum radiale", "1st Metacarpal Base (APL)",
               "M. abductor pollicis longus (primary radial thumb base insertion!)",
               ER::Hand, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.82f, 0.86f, 0.56f, 0.88f, 0.35f, 0.32f, 0, 0, 0, 6.5f, 5.0f, 0.55f, 0.72f, 62.0f, 240.0f);
  b.add_paired("HandMeta1", "TA2:1303b", "Corpus ossis metacarpi I — Margo radialis", "1st Metacarpal Radial Crest (Opponens)",
               "M. opponens pollicis (entire anterolateral thumb metacarpal shaft)",
               ER::Hand, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Crest,
               0.86f, 0.52f, 0.72f, 0.78f, 0.0, 0.62f, 0, 1.0f, 0, 15.0f, 4.5f, 0.45f, 0.64f, 115.0f, 195.0f);
  b.add_paired("HandMeta2", "TA2:1304a", "Basis ossis metacarpi II — Dorsalis", "2nd Metacarpal Dorsal Base (ECRL)",
               "M. extensor carpi radialis longus (radial wrist extensor!)",
               ER::Hand, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.74f, 0.88f, 0.16f, 0.45f, 0.25f, -0.85f, 0, 0, 0, 6.5f, 5.0f, 0.55f, 0.72f, 68.0f, 340.0f);
  b.add_paired("HandMeta2", "TA2:1304b", "Basis ossis metacarpi II — Palmaris", "2nd Metacarpal Palmar Base (FCR)",
               "M. flexor carpi radialis (primary wrist flexor insertion!)",
               ER::Hand, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.62f, 0.88f, 0.86f, 0.25f, 0.20f, 0.94f, 0, 0, 0, 6.5f, 5.0f, 0.50f, 0.70f, 65.0f, 360.0f);
  b.add_paired("HandMeta3", "TA2:1305a", "Processus styloideus ossis metacarpi III", "3rd Metacarpal Styloid (ECRB)",
               "M. extensor carpi radialis brevis (central wrist power extensor!)",
               ER::Hand, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.76f, 0.92f, 0.16f, 0.45f, 0.45f, -0.77f, 0, 0, 0, 6.5f, 5.0f, 0.60f, 0.74f, 64.0f, 380.0f);
  b.add_paired("HandMeta3", "TA2:1305b", "Crista palmaris ossis metacarpi III", "3rd Metacarpal Palmar Ridge (Adductor Pollicis)",
               "M. adductor pollicis (caput transversum — power key-pinch origin!)",
               ER::Hand, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Crest,
               0.50f, 0.50f, 0.88f, 0.10f, 0.0, 0.99f, 0, 1.0f, 0, 18.0f, 4.0f, 0.45f, 0.62f, 110.0f, 290.0f);
  b.add_paired("HandMeta4", "TA2:1306", "Corpus & Basis ossis metacarpi IV", "4th Metacarpal Interosseous Shaft",
               "Mm. interossei dorsales II/III & palmaris II; Lig. metacarpeum transversum profundum",
               ER::Hand, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.50f, 0.52f, 0.50f, 0.50f, 0.0, 0.86f, 0, 1.0f, 0, 18.0f, 4.5f, 0.25f, 0.52f, 105.0f, 160.0f);
  b.add_paired("HandMeta5", "TA2:1307a", "Basis ossis metacarpi V — Tuberculum ulnare", "5th Metacarpal Base Tubercle (ECU)",
               "M. extensor carpi ulnaris; Lig. pisometacarpale", ER::Hand, EK::MuscleInsertion,
               EH::Fibrocartilaginous, EM::Tubercle,
               0.18f, 0.88f, 0.24f, -0.78f, 0.25f, -0.58f, 0, 0, 0, 6.5f, 5.0f, 0.60f, 0.74f, 62.0f, 320.0f);
  b.add_paired("HandMeta5", "TA2:1307b", "Corpus ossis metacarpi V — Margo ulnaris", "5th Metacarpal Ulnar Crest (Opponens DM)",
               "M. opponens digiti minimi (entire ulnar shaft margin)", ER::Hand, EK::MuscleInsertion,
               EH::FibrousPeriosteal, EM::Crest,
               0.18f, 0.50f, 0.68f, -0.82f, 0.0, 0.56f, 0, 1.0f, 0, 16.0f, 4.0f, 0.40f, 0.62f, 95.0f, 155.0f);
  b.add_paired("HandThumbSesamoids", "TA2:1319", "Ossa sesamoidea pollicis (Radiale & Ulnare)", "Thumb MCP Sesamoids (FPB & AdP)",
               "M. flexor pollicis brevis (radial); M. adductor pollicis (ulnar); Volar plate",
               ER::Hand, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.50f, 0.50f, 0.85f, 0.0, 0.0, 0.99f, 1.0f, 0, 0, 5.0f, 4.0f, 0.0f, 0.55f, 45.0f, 340.0f);

  // Hand Phalanges: Thumb + Digits 2..5 key flexor/extensor tendon insertions (16 x 2 = 32)
  b.add_paired("HandProxP1", "TA2:1313a", "Basis phalangis proximalis I — Dorsalis", "Thumb PP Dorsal Base (EPB)",
               "M. extensor pollicis brevis; M. abductor pollicis brevis (radial); M. adductor pollicis (ulnar)",
               ER::Hand, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.50f, 0.88f, 0.16f, 0.0, 0.25f, -0.96f, 1.0f, 0, 0, 6.0f, 4.0f, 0.30f, 0.62f, 52.0f, 220.0f);
  b.add_paired("HandDistP1", "TA2:1315a", "Basis phalangis distalis I — Palmaris (FPL)", "Thumb DP Palmar Base (FPL)",
               "M. flexor pollicis longus (power pinch terminal tendon!)",
               ER::Hand, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tuberosity,
               0.50f, 0.82f, 0.88f, 0.0, 0.15f, 0.98f, 1.0f, 0, 0, 5.5f, 4.0f, 0.0f, 0.70f, 48.0f, 360.0f);
  b.add_paired("HandDistP1", "TA2:1315b", "Basis phalangis distalis I — Dorsalis (EPL)", "Thumb DP Dorsal Base (EPL)",
               "M. extensor pollicis longus (terminal thumb extension)",
               ER::Hand, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.50f, 0.86f, 0.14f, 0.0, 0.25f, -0.96f, 1.0f, 0, 0, 5.5f, 3.5f, 0.0f, 0.65f, 42.0f, 210.0f);
  for (int d = 2; d <= 5; ++d) {
    const std::string ds = std::to_string(d);
    b.add_paired(("HandProxP" + ds).c_str(), ("TA2:1313p" + ds).c_str(),
                 ("Cristae phalangis proximalis digiti " + ds).c_str(),
                 ("Digit " + ds + " PP Flexor Sheath & Interossei").c_str(),
                 "Vagina fibrosa (A2 pulley lateral crests); Mm. interossei & lumbricales; Collateral ligs",
                 ER::Hand, EK::Ligament, EH::FibrousPeriosteal, EM::Crest,
                 0.50f, 0.56f, 0.82f, 0.0, 0.0, 0.99f, 0, 1.0f, 0, 11.0f, 3.5f, 0.20f, 0.55f, 65.0f, 240.0f);
    b.add_paired(("HandMidP" + ds).c_str(), ("TA2:1314m" + ds).c_str(),
                 ("Phalanx media digiti " + ds + " (FDS & Central Slip)").c_str(),
                 ("Digit " + ds + " MP FDS Chiasm & Extensor Central Slip").c_str(),
                 "M. flexor digitorum superficialis (Camper's chiasm palmar crests); M. EDC central slip (dorsal base)",
                 ER::Hand, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Crest,
                 0.50f, 0.64f, 0.84f, 0.0, 0.0, 0.99f, 0, 1.0f, 0, 7.5f, 3.5f, 0.20f, 0.60f, 52.0f, 280.0f);
    b.add_paired(("HandDistP" + ds).c_str(), ("TA2:1315d" + ds).c_str(),
                 ("Basis phalangis distalis digiti " + ds + " (FDP & EDC)").c_str(),
                 ("Digit " + ds + " DP FDP Flexor & Terminal Extensor").c_str(),
                 "M. flexor digitorum profundus (palmar base — jersey finger site!); M. EDC terminal slip (dorsal base)",
                 ER::Hand, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tuberosity,
                 0.50f, 0.82f, 0.86f, 0.0, 0.15f, 0.98f, 1.0f, 0, 0, 4.5f, 3.5f, 0.0f, 0.65f, 36.0f, 310.0f);
  }

  // =========================================================================
  // 9. FOOT: 7 TARSALS, 5 METATARSALS, SESAMOIDS & PHALANGES (34 x 2 = 68 sites!)
  // =========================================================================
  // Calcaneus (`Cal_L` / `Cal_R`: 8 x 2 = 16)
  b.add_paired("Cal", "TA2:1447", "Tuber calcanei — Area media (Achilles Tendon)", "Calcaneal Tuberosity (Achilles Tendon)",
               "Tendo calcaneus (Achilles: M. gastrocnemius & M. soleus) + M. plantaris (highest tensile load enthesis in foot!)",
               ER::Foot, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tuberosity,
               0.50f, 0.44f, 0.04f, 0.0, -0.05f, -0.99f, 1.0f, 0, 0, 13.0f, 10.5f, 1.35f, 0.94f, 480.0f, 4200.0f);
  b.add_paired("Cal", "TA2:1448", "Processus medialis tuberis calcanei", "Medial Calcaneal Process (Plantar Fascia)",
               "Aponeurosis plantaris (classic heel-spur enthesophyte site!); M. abductor hallucis; M. flexor digitorum brevis",
               ER::Foot, EK::AponeurosisFascia, EH::Fibrocartilaginous, EM::Tuberosity,
               0.32f, 0.10f, 0.24f, -0.25f, -0.94f, 0.22f, 0.20f, 0.0, 0.98f, 14.0f, 9.0f, 1.20f, 0.90f, 310.0f, 1850.0f);
  b.add_paired("Cal", "TA2:1449", "Processus lateralis tuberis calcanei", "Lateral Calcaneal Process",
               "M. abductor digiti minimi; Lateral band of plantar aponeurosis",
               ER::Foot, EK::MuscleOrigin, EH::Fibrocartilaginous, EM::Tubercle,
               0.76f, 0.12f, 0.26f, 0.45f, -0.88f, 0.15f, 0, 0, 0, 9.0f, 7.0f, 0.95f, 0.82f, 165.0f, 640.0f);
  b.add_paired("Cal", "TA2:1451", "Sustentaculum tali (Calcaneus)", "Sustentaculum Tali (Spring & Deltoid Lig)",
               "Lig. calcaneonaviculare plantare (spring lig!); Lig. deltoideum (tibiocalcaneal); Sulcus tendinis m. FHL underneath",
               ER::Foot, EK::Ligament, EH::Fibrocartilaginous, EM::EpicondyleProcess,
               0.12f, 0.64f, 0.56f, -0.92f, 0.25f, 0.28f, 0, 0.15f, 0.98f, 11.0f, 7.0f, 0.95f, 0.80f, 220.0f, 1480.0f);
  b.add_paired("Cal", "TA2:1453", "Trochlea fibularis calcanei", "Peroneal Trochlea (Fibularis Pulley)",
               "Retinaculum mm. fibularium inferius (separates fibularis brevis above & fibularis longus below!)",
               ER::Foot, EK::TendonGroove, EH::OsteofibrousGroove, EM::Tubercle,
               0.94f, 0.36f, 0.54f, 0.96f, -0.15f, 0.22f, 0.12f, -0.35f, 0.92f, 10.0f, 6.0f, 1.15f, 0.80f, 130.0f, 580.0f);
  b.add_paired("Cal", "TA2:1450", "Tuberculum calcanei anterius", "Anterior Calcaneal Tubercle (Plantar Ligs)",
               "Lig. plantare longum; Lig. calcaneocuboideum plantare (short plantar arch stabilizer!)",
               ER::Foot, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
               0.52f, 0.14f, 0.78f, 0.0, -0.96f, 0.25f, 0, 0, 1.0f, 11.0f, 7.5f, 0.85f, 0.82f, 210.0f, 1320.0f);
  b.add_paired("Cal", "TA2:1454", "Sinus tarsi & Sulcus calcanei (EDB & Cervical Lig)", "Sinus Tarsi Floor (EDB & Talocalcaneal Lig)",
               "M. extensor digitorum brevis; M. extensor hallucis brevis; Lig. talocalcaneum interosseum; Lig. cervicale",
               ER::Foot, EK::Ligament, EH::Fibrocartilaginous, EM::Fossa,
               0.74f, 0.68f, 0.72f, 0.45f, 0.84f, 0.28f, 0.72f, 0.15f, 0.68f, 13.0f, 7.5f, -0.75f, 0.74f, 240.0f, 920.0f);
  b.add_paired("Cal", "TA2:1452c", "Facies lateralis calcanei — Tuberculum CFL", "Calcaneal CFL Footprint",
               "Lig. calcaneofibulare (CFL — lateral subtalar/ankle stabilizer)",
               ER::Foot, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
               0.92f, 0.54f, 0.34f, 0.96f, 0.10f, -0.25f, 0, 0, 0, 8.0f, 6.5f, 0.65f, 0.74f, 105.0f, 740.0f);

  // Talus (`Tal_L` / `Tal_R`: 4 x 2 = 8)
  b.add_paired("Tal", "TA2:1443m", "Facies medialis tali (Deep Deltoid)", "Medial Talus (Deep Tibiotalar Lig)",
               "Lig. tibiotalare posterius & anterius (deep deltoid band)", ER::Foot, EK::Ligament,
               EH::Fibrocartilaginous, EM::Fossa,
               0.12f, 0.44f, 0.38f, -0.96f, -0.15f, -0.22f, 0, 0, 0, 9.0f, 7.0f, -0.45f, 0.68f, 145.0f, 1180.0f);
  b.add_paired("Tal", "TA2:1443l", "Collum & Processus lateralis tali (ATFL)", "Lateral Talar Neck (ATFL Footprint)",
               "Lig. talofibulare anterius (ATFL — most commonly sprained ligament in body!)",
               ER::Foot, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
               0.88f, 0.46f, 0.64f, 0.88f, -0.10f, 0.46f, 0, 0, 0, 8.5f, 6.5f, 0.50f, 0.70f, 125.0f, 680.0f);
  b.add_paired("Tal", "TA2:1445", "Sulcus tendinis m. flexoris hallucis longi", "Posterior Talar FHL Groove",
               "Tendo m. flexoris hallucis longi (between medial & lateral posterior tubercles); PTFL",
               ER::Foot, EK::TendonGroove, EH::OsteofibrousGroove, EM::Sulcus,
               0.42f, 0.32f, 0.08f, -0.18f, -0.20f, -0.96f, -0.25f, 0.94f, 0.20f, 9.0f, 5.0f, -0.70f, 0.50f, 95.0f, 520.0f);
  b.add_paired("Tal", "TA2:1442", "Collum tali — Facies dorsalis", "Dorsal Talar Neck (Talonavicular & Capsule)",
               "Lig. talonaviculare dorsale; Capsula articularis talocruralis anterior",
               ER::Foot, EK::Ligament, EH::FibrousPeriosteal, EM::Crest,
               0.50f, 0.72f, 0.76f, 0.0, 0.86f, 0.50f, 1.0f, 0, 0, 11.0f, 6.0f, 0.35f, 0.58f, 130.0f, 540.0f);

  // Navicular, Cuboid, Cuneiforms (`Nav`, `Cub`, `MedCun`, `InterCun`, `LatCun`: 8 x 2 = 16)
  b.add_paired("Nav", "TA2:1461", "Tuberositas ossis navicularis", "Navicular Tuberosity (Tibialis Posterior)",
               "M. tibialis posterior (principal medial longitudinal arch suspender!); Lig. calcaneonaviculare plantare",
               ER::Foot, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tuberosity,
               0.08f, 0.36f, 0.46f, -0.94f, -0.28f, -0.18f, 0, 0, 0, 9.5f, 7.5f, 1.15f, 0.86f, 185.0f, 1420.0f);
  b.add_paired("Nav", "TA2:1460", "Facies dorsalis navicularis", "Dorsal Navicular Ligaments",
               "Lig. talonaviculare; Ligg. cuneonavicularia dorsalia", ER::Foot, EK::Ligament,
               EH::FibrousPeriosteal, EM::Crest,
               0.52f, 0.86f, 0.54f, 0.05f, 0.96f, 0.25f, 1.0f, 0, 0, 10.0f, 5.5f, 0.25f, 0.55f, 115.0f, 520.0f);
  b.add_paired("Cub", "TA2:1466", "Tuberositas & Sulcus tendinis m. fibularis longi", "Cuboid Tuberosity & Peroneal Sulcus",
               "Tendo m. fibularis longi (plantar pulley groove!); Lig. plantare longum; M. FHB slip",
               ER::Foot, EK::TendonGroove, EH::OsteofibrousGroove, EM::Sulcus,
               0.54f, 0.14f, 0.58f, 0.25f, -0.94f, 0.22f, 0.82f, 0.0, 0.56f, 12.0f, 6.0f, -0.75f, 0.72f, 175.0f, 940.0f);
  b.add_paired("Cub", "TA2:1465", "Facies dorsalis cuboidei (Bifurcate Lig)", "Dorsal Cuboid (Bifurcate & Dorsal Ligs)",
               "Lig. bifurcatum (calcaneocuboid band); Ligg. tarsometatarsea dorsalia IV-V",
               ER::Foot, EK::Ligament, EH::FibrousPeriosteal, EM::Crest,
               0.50f, 0.86f, 0.44f, 0.20f, 0.96f, -0.18f, 0, 0, 0, 9.0f, 6.0f, 0.25f, 0.52f, 105.0f, 480.0f);
  b.add_paired("MedCun", "TA2:1462m", "Os cuneiforme mediale — Facies medialis", "Medial Cuneiform (Tibialis Anterior)",
               "M. tibialis anterior (medial/plantar primary dorsiflexor insertion!); M. tibialis posterior",
               ER::Foot, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tuberosity,
               0.12f, 0.28f, 0.58f, -0.92f, -0.35f, 0.18f, 0, 0, 1.0f, 10.0f, 6.5f, 0.65f, 0.78f, 145.0f, 960.0f);
  b.add_paired("MedCun", "TA2:1462l", "Os cuneiforme mediale — Lisfranc Facet", "Medial Cuneiform Lisfranc Ligament Anchor",
               "Lig. cuneometatarseum interosseum I (Lisfranc ligament — midfoot keystone!); M. fibularis longus",
               ER::Foot, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
               0.88f, 0.36f, 0.72f, 0.88f, -0.25f, 0.40f, 0, 0, 0, 7.5f, 6.0f, 0.45f, 0.74f, 105.0f, 1280.0f);
  b.add_paired("InterCun", "TA2:1463", "Os cuneiforme intermedium — Plantar/Dorsal", "Intermediate Cuneiform (Tib Post & TMT Ligs)",
               "M. tibialis posterior (plantar slip); Ligg. tarsometatarsea dorsalia & plantaria",
               ER::Foot, EK::Ligament, EH::FibrousPeriosteal, EM::Crest,
               0.50f, 0.20f, 0.50f, 0.0, -0.98f, 0.15f, 0, 0, 0, 6.5f, 5.0f, 0.0f, 0.52f, 68.0f, 420.0f);
  b.add_paired("LatCun", "TA2:1464", "Os cuneiforme laterale — Plantaris", "Lateral Cuneiform (FHB & Adductor Hallucis)",
               "M. flexor hallucis brevis; M. adductor hallucis (oblique head); M. tibialis posterior",
               ER::Foot, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Tuberosity,
               0.50f, 0.18f, 0.54f, 0.0, -0.98f, 0.15f, 0, 0, 0, 7.5f, 5.5f, 0.25f, 0.60f, 88.0f, 460.0f);

  // Metatarsals 1..5, Sesamoids & Toe Phalanges (14 x 2 = 28)
  b.add_paired("FootMeta1", "TA2:1469a", "Basis ossis metatarsi I — Tuberculum laterale", "1st Metatarsal Plantar-Lateral Base (Fibularis Longus)",
               "M. fibularis longus (plantar first-ray plantarflexor & transverse arch sling!)",
               ER::Foot, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tuberosity,
               0.82f, 0.20f, 0.16f, 0.65f, -0.72f, -0.22f, 0, 0, 0, 9.0f, 6.5f, 0.85f, 0.82f, 135.0f, 940.0f);
  b.add_paired("FootMeta1", "TA2:1469b", "Basis ossis metatarsi I — Facies medialis", "1st Metatarsal Medial Base (Tibialis Anterior)",
               "M. tibialis anterior (anterior slip)", ER::Foot, EK::MuscleInsertion,
               EH::Fibrocartilaginous, EM::Tubercle,
               0.14f, 0.36f, 0.16f, -0.92f, -0.28f, -0.25f, 0, 0, 0, 8.0f, 6.0f, 0.60f, 0.74f, 105.0f, 680.0f);
  b.add_paired("FootMeta2", "TA2:1470", "Basis ossis metatarsi II (Lisfranc Insertion)", "2nd Metatarsal Base (Lisfranc Keystone)",
               "Lig. cuneometatarseum interosseum I (Lisfranc lig!); M. adductor hallucis; Mm. interossei dorsales I/II",
               ER::Foot, EK::Ligament, EH::Fibrocartilaginous, EM::Tubercle,
               0.18f, 0.36f, 0.12f, -0.86f, -0.28f, -0.42f, 0, 0, 0, 7.5f, 5.5f, 0.55f, 0.76f, 105.0f, 1280.0f);
  b.add_paired("FootMeta3", "TA2:1471", "Basis & Corpus ossis metatarsi III", "3rd Metatarsal Shaft (Adductor Hallucis & Interossei)",
               "M. adductor hallucis (caput obliquum); Mm. interossei dorsales II/III & plantaris I",
               ER::Foot, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.50f, 0.36f, 0.42f, 0.0, -0.75f, -0.65f, 0, 0, 1.0f, 16.0f, 4.5f, 0.25f, 0.54f, 120.0f, 340.0f);
  b.add_paired("FootMeta4", "TA2:1472", "Basis & Corpus ossis metatarsi IV", "4th Metatarsal Shaft (Interossei)",
               "Mm. interossei dorsales III/IV & plantaris II; M. adductor hallucis (oblique head)",
               ER::Foot, EK::MuscleOrigin, EH::FibrousPeriosteal, EM::Line,
               0.50f, 0.36f, 0.42f, 0.0, -0.75f, -0.65f, 0, 0, 1.0f, 15.0f, 4.5f, 0.25f, 0.54f, 115.0f, 310.0f);
  b.add_paired("FootMeta5", "TA2:1473a", "Tuberositas ossis metatarsi V (Styloid)", "5th Metatarsal Tuberosity (Fibularis Brevis)",
               "M. fibularis brevis; Lateral band of plantar aponeurosis (classic Jones/avulsion zone!)",
               ER::Foot, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tuberosity,
               0.92f, 0.42f, 0.10f, 0.85f, -0.15f, -0.50f, 0, 0, 0, 9.5f, 7.0f, 1.15f, 0.88f, 160.0f, 920.0f);
  b.add_paired("FootMeta5", "TA2:1473b", "Basis dorsalis ossis metatarsi V (Fibularis Tertius)", "5th Metatarsal Dorsal Base (Fibularis Tertius)",
               "M. fibularis tertius; M. flexor digiti minimi brevis (plantar base)",
               ER::Foot, EK::MuscleInsertion, EH::FibrousPeriosteal, EM::Tubercle,
               0.62f, 0.84f, 0.24f, 0.25f, 0.95f, -0.18f, 0, 0, 0, 8.5f, 5.5f, 0.45f, 0.65f, 95.0f, 320.0f);
  b.add_paired("FootSesaMed", "TA2:1487m", "Os sesamoideum mediale (Tibiale) hallucis", "Medial Hallux Sesamoid (FHB & AbdH)",
               "M. flexor hallucis brevis (medial head); M. abductor hallucis; Plantar plate",
               ER::Foot, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.50f, 0.30f, 0.50f, 0.0, -0.96f, 0.25f, 0, 0, 0, 5.5f, 4.5f, 0.0f, 0.60f, 58.0f, 680.0f);
  b.add_paired("FootSesaLat", "TA2:1487l", "Os sesamoideum laterale (Fibulare) hallucis", "Lateral Hallux Sesamoid (FHB & AddH)",
               "M. flexor hallucis brevis (lateral head); M. adductor hallucis (oblique & transverse heads)",
               ER::Foot, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.50f, 0.30f, 0.50f, 0.0, -0.96f, 0.25f, 0, 0, 0, 5.5f, 4.5f, 0.0f, 0.60f, 56.0f, 640.0f);
  b.add_paired("FootProxP1", "TA2:1481a", "Basis phalangis proximalis I (EHB & Intrinsics)", "Hallux PP Base (EHB, AbdH & AddH)",
               "M. extensor hallucis brevis (dorsal); M. abductor hallucis (medial); M. adductor hallucis (lateral)",
               ER::Foot, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.50f, 0.78f, 0.16f, 0.0, 0.85f, -0.52f, 1.0f, 0, 0, 7.5f, 5.0f, 0.35f, 0.68f, 82.0f, 440.0f);
  b.add_paired("FootDistP1", "TA2:1483a", "Basis phalangis distalis I — Plantaris (FHL)", "Hallux DP Plantar Base (FHL Push-Off)",
               "M. flexor hallucis longus (primary toe-off sprint propellant tendon!)",
               ER::Foot, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tuberosity,
               0.50f, 0.18f, 0.18f, 0.0, -0.94f, -0.32f, 1.0f, 0, 0, 6.5f, 4.5f, 0.0f, 0.74f, 68.0f, 860.0f);
  b.add_paired("FootDistP1", "TA2:1483b", "Basis phalangis distalis I — Dorsalis (EHL)", "Hallux DP Dorsal Base (EHL)",
               "M. extensor hallucis longus", ER::Foot, EK::MuscleInsertion,
               EH::Fibrocartilaginous, EM::Tubercle,
               0.50f, 0.84f, 0.18f, 0.0, 0.92f, -0.38f, 1.0f, 0, 0, 6.0f, 4.5f, 0.0f, 0.68f, 56.0f, 380.0f);
  b.add_paired("FootDistP2", "TA2:1483t2", "Basis phalangis distalis II (FDL & EDL)", "Toe 2 DP Flexor & Extensor Insertion",
               "M. flexor digitorum longus (plantar); M. extensor digitorum longus (dorsal)",
               ER::Foot, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
               0.50f, 0.24f, 0.18f, 0.0, -0.92f, -0.38f, 0, 0, 0, 4.5f, 3.5f, 0.0f, 0.58f, 34.0f, 220.0f);
  b.add_paired("FootMidP2", "TA2:1482t2", "Phalanx media II (FDB & EDB)", "Toe 2 MP FDB & Extensor Hood",
               "M. flexor digitorum brevis (split plantar slips); M. extensor digitorum brevis",
               ER::Foot, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Crest,
               0.50f, 0.28f, 0.38f, 0.0, -0.95f, -0.25f, 0, 0, 0, 4.5f, 3.5f, 0.0f, 0.55f, 32.0f, 180.0f);
  for (int t = 3; t <= 5; ++t) {
    const std::string ts = std::to_string(t);
    b.add_paired(("FootDistP" + ts).c_str(), ("TA2:1483t" + ts).c_str(),
                 ("Basis phalangis distalis " + ts + " (FDL & EDL)").c_str(),
                 ("Toe " + ts + " DP FDL & EDL Insertion").c_str(),
                 "M. flexor digitorum longus (plantar); M. extensor digitorum longus (dorsal)",
                 ER::Foot, EK::MuscleInsertion, EH::Fibrocartilaginous, EM::Tubercle,
                 0.50f, 0.25f, 0.20f, 0.0, -0.92f, -0.35f, 0, 0, 0, 4.0f, 3.0f, 0.0f, 0.55f, 28.0f, 185.0f);
  }
}

std::vector<EnthesisSiteSpec> build_canonical_enthesis_atlas() {
  AtlasBuilder b;
  b.sites.reserve(780u);

  append_atlas_axial_sites(b);
  append_atlas_limb_sites(b);

  return b.sites;
}

}  // namespace entheses_detail

using namespace entheses_detail;

const std::vector<EnthesisSiteSpec>& canonical_enthesis_atlas() {
  static const std::vector<EnthesisSiteSpec> kAtlas = build_canonical_enthesis_atlas();
  return kAtlas;
}

const std::vector<const EnthesisSiteSpec*>& entheses_for_bone(std::string_view bone_name) {
  static const std::unordered_map<std::string, std::vector<const EnthesisSiteSpec*>> kMap = [] {
    std::unordered_map<std::string, std::vector<const EnthesisSiteSpec*>> m;
    for (const auto& s : canonical_enthesis_atlas()) {
      m[s.bone_name].push_back(&s);
    }
    return m;
  }();
  static const std::vector<const EnthesisSiteSpec*> kEmpty;
  auto it = kMap.find(std::string(bone_name));
  return (it != kMap.end()) ? it->second : kEmpty;
}

}  // namespace bs::anatomy
