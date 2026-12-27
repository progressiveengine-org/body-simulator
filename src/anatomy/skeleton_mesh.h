// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 2B Complete 206-Bone Procedural Parametric Adult Skeleton Synthesizer (`bs_anatomy`).
 *
 * Synthesizes watertight, smooth-shaded 3D meshes for the complete canonical adult human
 * skeleton (80 axial + 126 appendicular = 206 bones), plus 32 individual permanent teeth,
 * 23 intervertebral discs, pubic symphysis fibrocartilage, and 20 hyaline costal cartilages,
 * driven 100% by `BodyGenome` and `SkeletonMorphometry` — zero static GLB dependencies.
 *
 * Topologically exact features guaranteed across adult ages 18-95, sexes, statures,
 * and physiological states:
 *   - Cranium & facial skeleton: frontal/brow ridges, temporal fossae, orbital cavities,
 *     piriform nasal aperture with nasal bridge & vomer septum, open zygomatic arches,
 *     mastoid processes & external acoustic meatus, TMJ + articulated mandible, open
 *     foramen magnum, 32 individual permanent teeth (DentalEnamel), and hyoid bone.
 *   - Articulated 24-vertebra spine (C1 Atlas ring, C2 Axis with dens, C3-C7 cervical with
 *     transverse foramina, T1-T12 thoracic, L1-L5 lumbar with articular facets), continuous
 *     open spinal canal, 23 intervertebral discs, sacrum with 4 pairs sacral foramina, coccyx.
 *   - Thoracic cage: 3-part sternum (manubrium, body, xiphoid), 12 pairs of flat ribbon ribs,
 *     and separate translucent hyaline costal cartilages (pairs 1-10) forming the costal arch.
 *   - Dimorphic Pelvis: watertight concave iliac wings, smooth iliac crests, ASIS/AIIS/PSIS,
 *     closed ischiopubic rings framing twin obturator foramina, dimorphic subpubic arch with
 *     pubic fibrocartilage symphysis, greater/lesser sciatic notches, and acetabular sockets.
 *   - Complete Appendicular Skeleton: watertight Scapulae (spine, acromion, coracoid, glenoid),
 *     S-curved Clavicles, Humeri, Ulnae (olecranon), Radii, 27-bone articulated Hands (8 carpals,
 *     5 metacarpals, 14 phalanges per side), Full Femora (head/neck/trochanters/condyles/notch),
 *     Patellae, Tibiae, Fibulae (ankle mortise), and 26-bone articulated Feet calibrated to
 *     Wave 2 `PedalRaySpec` (7 tarsals, 5 metatarsals, 14 pedal phalanges per side).
 *   - Physically based Beer-Lambert Digital X-Ray Radiograph (DRR) synthesizer using real
 *     cortical/trabecular/cartilage/enamel Hounsfield Unit (HU) attenuation.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "anatomy/skeleton_spec.h"

namespace bs::anatomy {

enum class BoneMaterialKind : uint32_t {
  CorticalBone = 0u,
  IntervertebralDisc = 1u,
  CostalCartilage = 2u,
  DentalEnamel = 3u,
  PubicSymphysis = 4u,           // Age-dependent fibrocartilage -> senescent ossification/synostosis
  EndostealMarrow = 5u,          // Inner endosteal wall / medullary canal & trabecular marrow
  NeoplasticOsteoid = 6u,        // Malignant osteosarcoma osteoid matrix & sunburst periosteal spicules
  OsteolyticLesion = 7u,         // Cortical destruction / punched-out myeloma lytic bone cavity
  SyndesmophyteOssification = 8u,// Pathological syndesmophyte / marginal osteophyte ossified bridging
  NeuralCanal = 9u,              // Cranial nerves & bony neural canals (CN I-XII, Dorello's canal, facial canal)
  ArterialCanal = 10u,           // Endocranial arterial canals (Internal Carotid Artery, Middle Meningeal Artery)
  VenousSinusGroove = 11u,       // Dural venous sinuses (Transverse, Sigmoid, Superior/Inferior Petrosal, Torcular)
  LabyrinthMembrane = 12u,       // Inner ear labyrinth (Cochlea, Semicircular Canals, Vestibular Aqueduct, Tympanic)
  AirCellCavity = 13u,           // Pneumatized cavities (Mastoid antrum & air cells, EAC, Musculotubal canal)
  DentalDentin = 14u,            // Tubular mineralized tooth dentin core (~1750 HU, secondary dentin narrows pulp with age)
  DentalPulp = 15u,              // Vascular/innervated coronal pulp chamber & root canals (~35 HU, radiolucent)
  CariesLesion = 16u,            // Demineralized necrotic enamel/dentin carious cavity (~65 HU, dark bitewing shadow)
  TrabecularArch = 17u,          // Wolff's law anisotropic compressive/tensile trabecular arches framing Ward's triangle
  ArticularCartilage = 18u,      // Smooth pearlescent hyaline articular cartilage capping synovial joint surfaces (~95 HU)
  DentalPlaque = 19u,            // Soft matte creamy-yellow supragingival bacterial biofilm pellicle (~18 HU, radiolucent)
  DentalCalculus = 20u,          // Mineralized chalky-amber supragingival/subgingival dental tartar crust (~960 HU, radiopaque)
  DentalAmalgam = 21u,           // Metallic silver-mercury alloy dental filling (~8500 HU, ultra-radiopaque)
  DentalCompositeResin = 22u,    // Tooth-colored nanoceramic resin composite filling (~1450 HU, moderately radiopaque)
  DentalGoldAlloy = 23u,         // High-noble 18k yellow dental gold crown/inlay (~14000 HU, peak metallic radiopacity)
  DentalCeramicCrown = 24u,      // Monolithic zirconia / porcelain prosthetic crown & bridge (~3200 HU, bright radiopaque)
  TitaniumImplant = 25u,         // Grade-5 Ti-6Al-4V helically threaded endosseous dental implant & abutment (~4800 HU)
  PurulentAbscessPus = 26u,      // Creamy yellow-green purulent exudate inside necrotic pulp / periapical abscess (~22 HU)
  GuttaPerchaEndo = 27u,         // Radiopaque pink-orange gutta-percha root canal obturation cone (~2600 HU)
  CobaltChromeAlloy = 28u,       // Mirror-polished CoCrMo surgical alloy (spinal rods, hip/knee prosthesis, ~10500 HU)
  AnodizedTitaniumBlue = 29u,    // Type-II clinical anodized royal-blue Grade-5 Ti-6Al-4V plates & tulips (~4800 HU)
  PeekPolymerCage = 30u,         // Radiolucent medical PEEK spinal interbody cage polymer (~110 HU, visible via Ti markers)
  PmmaBoneCement = 31u,          // Radiopaque BaSO4-loaded polymethylmethacrylate orthopedic bone cement (~1600 HU)
  FibrousLigament = 32u,         // Phase 3.1 dense parallel-fiber Type-I collagen ligament (~75 HU, pearly satin sheen)
  JointCapsule = 33u,            // Phase 3.1 fibrous synovial joint capsule sleeve (~60 HU, warm-ivory translucent)
  InterosseousMembrane = 34u,    // Phase 3.1 thin aponeurotic fibrous sheet (forearm, crural, obturator, ~55 HU)
  InjuredLigamentTear = 35u,     // Phase 3.1 acute Grade II-III sprain / hemorrhagic frayed collagen tear (~48 HU)
  SkeletalMuscleBelly = 36u,     // Phase 3.3 striated skeletal muscle belly (~55 HU, crimson myofibrils + epimysium SSS)
  DenseTendon = 37u,             // Phase 3.3 glistening pearly-ivory parallel Type-I collagen tendon (~72 HU)
  DeepFasciaAponeurosis = 38u,   // Phase 3.3 silvery-pearlescent aponeurotic fascia sheet (IT band, thoracolumbar, ~58 HU)
  FatiguedStrainedMuscle = 39u,  // Phase 3.3 hyperemic congested fatigued / acutely strained muscle belly (~50 HU)
  SubcutaneousAdipose = 40u,     // Phase 3.4 golden-yellow lobular subcutaneous hypodermis fat (~-95 HU)
  HumanSkin = 41u,               // Phase 3.4 multi-layer epidermis/dermis with hemoglobin & melanin SSS (~42 HU)
  ScleraCornea = 42u,            // Phase 3.4 moist glossy scleral globe & clear corneal dome (~35 HU)
  IrisBlue = 43u,                // Phase 3.4 fibrous blue stromal iris & dark central pupil aperture (~38 HU)
  LipMucosa = 44u,               // Phase 3.4 vascular vermilion labial mucosa with satin sheen (~40 HU)
  KeratinNail = 45u,             // Phase 3.4 translucent hard alpha-keratin fingernail/toenail plate (~120 HU)
  PeripheralNerve = 46u,         // Phase 3.5 myelinated peripheral nerve trunk / plexus cord (~32 HU, pearly gold)
  ModestyGarment = 47u,          // CENSORED-edition matte athletic modesty apparel over torso/pelvis (~-350 HU)
  // Reserved vertex-material blend ranges: 50..98 = MTJ muscle-tendon, 114..134 = Diaphragm MTJ,
  // 211..232 = articular cartilage blend, 233..255 = costal CCJ blend.
  // Phase 4-6 visceral organ, CNS, endocrine, lymphatic & vascular materials occupy IDs 100..210!
  CardiacMyocardium = 100u,      // Phase 4.1 striated cardiac myocardium wall (~45 HU, deep vascular crimson + satin)
  SystemicArtery = 101u,         // Phase 4.1 elastic/muscular oxygenated systemic artery (~42 HU, arterial crimson-coral)
  SystemicVein = 102u,           // Phase 4.1 deoxygenated systemic vein / vena cava (~38 HU, deep venous slate-plum)
  PulmonaryArtery = 103u,        // Phase 4.1 deoxygenated pulmonary trunk/arteries (~40 HU, dusky violet-blue)
  CardiacValveLeaflet = 104u,    // Phase 4.1 pearlescent fibrous endocardial valve cusp/leaflet & chordae (~58 HU)
  PericardialMembrane = 105u,    // Phase 4.1 semi-translucent fibrous/serous pericardial sac (~36 HU, pale ivory-blush)
  CardiacConductionFiber = 106u, // Phase 4.1 specialized SA/AV node, His bundle & Purkinje conduction fibers (~40 HU)
  LungParenchyma = 107u,         // Phase 4.2 aerated spongy lung lobe & visceral pleura (~-780 HU, coral-rose + anthracosis)
  TrachealCartilage = 108u,      // Phase 4.2 C-shaped hyaline tracheal cartilage ring (~+70 HU, pearlescent blue-white)
  BronchialWall = 109u,          // Phase 4.2 fibrocartilaginous bronchial tree & annular ligaments (~+35 HU, warm ivory-rose)
  LaryngealCartilage = 110u,     // Phase 4.2 opalescent thyroid/cricoid/arytenoid/epiglottis laryngeal cartilage (~+95 HU)
  DiaphragmMuscle = 111u,        // Phase 4.2 radial striated skeletal diaphragm dome & lumbar crura (~+50 HU)
  DiaphragmCentralTendon = 112u, // Phase 4.2 shimmering mother-of-pearl trefoil central aponeurotic tendon (~+70 HU)
  ParietalPleura = 113u,         // Phase 4.2 ultra-delicate serous parietal pleural sac (~+20 HU)
  // Note: 114..134 are reserved for feathered Diaphragm muscular-to-central-tendon vertex MTJ blends!
  HepaticParenchyma = 136u,      // Phase 4.3 glossy mahogany-burgundy liver & Glisson's capsule (~+60 HU)
  HepaticFalciformLigament = 137u,// Phase 4.3 pearlescent peritoneal falciform & round ligament fold (~+30 HU)
  GallbladderWall = 138u,        // Phase 4.3 rich olive-emerald smooth fibromuscular gallbladder sac (~+22 HU)
  BiliaryDuct = 139u,            // Phase 4.3 translucent amber-ochre extra-/intrahepatic biliary tree (~+28 HU)
  PortalVein = 140u,             // Phase 4.3 plum-indigo hepatic portal venous system (PV/SMV/splenic, ~+42 HU)
  PancreaticParenchyma = 141u,   // Phase 4.3 warm golden-tan lobulated exocrine pancreatic acini (~+45 HU)
  PancreaticDuct = 142u,         // Phase 4.3 luminous pale ivory Duct of Wirsung & Santorini tree (~+30 HU)
  SplenicParenchyma = 143u,      // Phase 4.3 deep royal plum-crimson glistening splenic capsule (~+52 HU)
  GiEsophagusMucosa = 144u,      // Phase 4.4 warm salmon-coral longitudinal muscular esophageal tube (~+38 HU)
  GiStomachWall = 145u,          // Phase 4.4 rosy-peach serosal gastric wall w/ subserosal vessels (~+32 HU)
  GiSmallIntestine = 146u,       // Phase 4.4 velvety coral-pink duodenum, jejunum & ileum coils (~+25 HU)
  GiColonWall = 147u,            // Phase 4.4 cool rosy-tan haustrated cecum, appendix & colon wall (~+15 HU)
  GiRectumWall = 148u,           // Phase 4.4 deeper muscular rose-plum presacral rectal ampulla (~+36 HU)
  GiTaeniaColi = 149u,           // Phase 4.4 pearlescent ivory longitudinal taeniae coli muscle bands (~+45 HU)
  GiMesenteryAdipose = 150u,     // Phase 4.4 golden-amber lobular mesenteric adipose & visceral peritoneum (~-75 HU)
  GiGastricMucosa = 151u,        // Phase 4.4 deep velvet-crimson corrugated internal gastric rugae mucosa (~+40 HU)
  RenalCapsule = 152u,           // Phase 4.5 glossy reddish-mahogany fibrous renal capsule (~+48 HU)
  RenalCortex = 153u,            // Phase 4.5 warm granular reddish-tan renal cortex & Bertin columns (~+45 HU)
  RenalMedullaPyramid = 154u,    // Phase 4.5 deep dusky striated crimson-plum medullary pyramids of Malpighi (~+42 HU)
  RenalPelvisUreter = 155u,      // Phase 4.5 pearlescent cream-ivory muscular renal calyces, pelvis & ureter (~+30 HU)
  AdrenalGland = 156u,           // Phase 4.5 saffron/ochre-gold lipid-rich suprarenal adrenal cortex (~+22 HU)
  UrinaryBladderWall = 157u,     // Phase 4.5 smooth rosy-apricot muscular urinary bladder detrusor wall (~+20 HU)
  UrethraMucosa = 158u,          // Phase 4.5 soft coral-rose dimorphic muscular urethral conduit (~+32 HU)
  CerebralCortex = 159u,         // Phase 4.6 gyral pinkish-ivory cortical gray matter w/ sulcal pia micro-vessels (~+36 HU)
  CerebralWhiteMatter = 160u,    // Phase 4.6 luminous pearly-ivory myelinated corpus callosum, tracts & arbor vitae (~+30 HU)
  DeepGrayNuclei = 161u,         // Phase 4.6 warm rosy-taupe thalamus, caudate, putamen, globus pallidus & limbic (~+37 HU)
  CerebellumFolia = 162u,        // Phase 4.6 finely horizontally foliated rosy-tan cerebellar cortex (~+36 HU)
  BrainstemSpinalCord = 163u,    // Phase 4.6 pearlescent cream-ivory midbrain, pons, medulla oblongata & spinal cord (~+32 HU)
  VentricularCsf = 164u,         // Phase 4.6 translucent crystalline aqua-cerulean CSF-filled ventricular cast (~+8 HU)
  ChoroidPlexus = 165u,          // Phase 4.6 velvety crimson-coral choroid plexus, pituitary & pineal gland (~+42 HU)
  MeningesDura = 166u,           // Phase 4.6 fibrous pearlescent silvery-ivory tentorium cerebelli, falx & dura mater (~+38 HU)
  LungCutParenchyma = 167u,      // Phase 4.x spongy honeycombed alveolar cutaway lung parenchyma & septal veins (~-760 HU)
  LiverCutParenchyma = 168u,     // Phase 4.x deep mahogany classic hexagonal lobular hepatic cut parenchyma (~+58 HU)
  HeartEndocardiumWall = 169u,   // Phase 4.x thick beveled myocardial cut rim, trabeculae carneae & pectinate muscles (~+46 HU)
  EndocrineThyroid = 170u,       // Phase 4.7 iodine-rich vascular reddish-plum lobulated thyroid gland (~+85 HU)
  EndocrineThymus = 171u,        // Phase 4.7 warm pinkish-peach -> golden fatty-involuted bilobed thymus (~+10..-55 HU)
  ReproductiveUterusProstate = 172u, // Phase 4.7 fibromuscular rose-terracotta myometrium / chestnut prostate stroma (~+40 HU)
  ReproductiveGonad = 173u,      // Phase 4.7 pearly almond-ivory ovary / lobulated seminal vesicle & vas deferens (~+35 HU)
  ReproductiveMucosa = 174u,     // Phase 4.7 soft coral-rose fallopian tube, fimbriae & endometrial mucosa (~+34 HU)
  LymphaticVessel = 175u,        // Phase 4.8 luminous pearlescent celadon-jade beaded lymphatic duct & cisterna chyli (~+15 HU)
  LymphNode = 176u,              // Phase 4.8 smooth encapsulated sage-emerald bean-shaped regional lymph node (~+32 HU)
  ReproductiveJunctionalZone = 177u,   // Phase 4.7 sub-mm dense dark burgundy-plum uterine junctional zone / prostatic central zone & surgical capsule (~+44 HU)
  ReproductiveGlandularStroma = 178u,  // Phase 4.7 sub-mm warm pinkish-amber prostatic PZ/TZ acinar parenchyma & testicular seminiferous lobules (~+38 HU)
  ReproductiveFollicleFluid = 179u,    // Phase 4.7 sub-mm translucent opalescent ovarian antral/Graafian follicle fluid & seminal vesicle honeycomb chamber (~+12 HU)
  ReproductivePeritonealFold = 180u,   // Phase 4.7 sub-mm silky translucent blush-ivory broad ligament (mesometrium/mesosalpinx/mesovarium) (~+28 HU)
  AutonomicGanglion = 181u,            // Phase 5B warm amber-ochre encapsulated sympathetic chain, prevertebral & dorsal root ganglion (~+35 HU)
  LymphoidMalt = 182u,                 // Phase 5C Waldeyer pharyngeal/palatine/lingual tonsils & Peyer/appendiceal MALT follicles (~+36 HU)
  ChyleLacteal = 183u,                 // Phase 5C postprandial milky-opalescent celadon-ivory Cisterna Chyli & mesenteric lacteals (~+12 HU)
  VisceralAdipose = 184u,              // Phase 6A warm amber-saffron perirenal, omental, epicardial, Retzius & Hoffa fat pads (~-88 HU)
  MammaryParenchyma = 185u,            // Phase 6A pearly rose-ivory lobulated mammary fibroglandular parenchyma & lactiferous ducts (~+28 HU)
  HairStrand = 186u,                   // Stage 3 pigmented alpha-keratin hair/brow/lash/beard strand (Marschner R/TT/TRT, ~+65 HU)
  HairStrandGray = 187u,               // Stage 3 unpigmented senescent silver-white keratin hair strand (IRF4 graying, ~+65 HU)
  ClothLayer0Cotton = 188u,            // Stage 4 outer cotton/poplin/twill jacket/coat layer (tinted by uClothColor0)
  ClothLayer0Heavy = 189u,             // Stage 4 outer heavy wool/waxed-canvas/quilted/hoodie/rubberized layer (uClothColor0)
  ClothLayer1Shirt = 190u,             // Stage 4 mid-layer scrub/flannel/plaid/henley/T-shirt/blouse (uClothColor1)
  ClothLayer1Knit = 191u,              // Stage 4 chunky ribbed/cable wool knit sweater/cardigan/gaiter (uClothColor1)
  ClothLayer2Trousers = 192u,          // Stage 4 diagonal twill denim jeans/cargo trousers/coveralls (uClothColor2)
  ClothLayer3Accent = 193u,            // Stage 4 accent vest/apron/fleece/shawl/safety-stripes/nitrile gloves (uClothColor3)
  GearLeather = 194u,                  // Stage 4 distressed saddle/charcoal leather boots, belts, straps & fingerless gloves
  GearMetalHardware = 195u,            // Stage 4 brushed steel/aluminum/brass/copper hardware (stethoscope, rims, clasps, tools)
  GearOpticalLens = 196u,              // Stage 4 dielectric anti-reflective eyeglass/goggle/binocular optical lenses
  NailKeratinPlate = 197u,             // Stage 4 biological alpha-keratin fingernail & toenail plates (~+120 HU)
  EyeTearMeniscus = 198u,              // Stage 4.7 translucent lacrimal tear meniscus ribbon along lower eyelid margin (IOR 1.337)
  EyeOcclusionShell = 199u,            // Stage 4.7 translucent MetaHuman-style eyelid contact shadow shell over sclera/iris
  CorneaRefractiveDome = 200u,         // Stage 4.7 separate outer convex transparent refractive cornea dome (IOR 1.376)
  TongueDorsumMucosa = 201u,           // Stage 4.9 specialized papillary lingual dorsum mucosa (filiform/fungiform/vallate, +45 HU)
  TongueVentralMucosa = 202u,          // Stage 4.9 thin translucent ventral tongue, frenulum & sublingual veins mucosa (+42 HU)
  OralPalateGingiva = 203u,            // Stage 4.9 stippled keratinized gingiva, hard palate rugae, soft palate & uvula (+44 HU)
  SalivaryGlandParenchyma = 204u,      // Stage 4.9 lobulated sublingual & submandibular salivary gland parenchyma (+34 HU)
  TearDropletRefractive = 205u,        // Stage 4.10 dynamic refractive tear lake, sessile droplets & wet cheek trails (IOR 1.337)
  HairVellusPeachFuzz = 206u,          // Stage 4.12 translucent 20-35 um facial peach-fuzz vellus hair (Pass 2T Chiang TT rim halo)
  AuricularElasticCartilage = 207u,    // Stage 4.13 yellow fibro-elastic pinna cartilage (`Cartilago auriculae`, +58 HU)
  NasalHyalineCartilage = 208u,        // Stage 4.14 opalescent blue-ivory nasal septal/lateral/alar hyaline cartilage (+65 HU)
  NasalRespiratoryMucosa = 209u,       // Stage 4.14 vascular glossy erectile turbinate & septal respiratory mucosa (+38 HU)
  NasalOlfactoryEpithelium = 210u,     // Stage 4.14 golden-ochre `Regio olfactoria` epithelium & sinus mucoperiosteum/exudate (+30 HU)
};

/// Phase H3 Native cylindrical BVH hair fiber segment (replaces 3-sided prism ribbons in the CPU path tracer
/// so 45K+ true 65-um strands trace with smooth circular cross-sections and 10x lower memory!).
struct HairCurveSeg {
  std::array<float, 3> p0{}, p1{};
  float r0 = 0.000045f, r1 = 0.000030f;
  float ao0 = 0.65f, ao1 = 0.85f;
  uint8_t mat_id = 186u;
  uint8_t joint_a = 4u, joint_b = 4u;
  float joint_wa = 1.0f;
};

struct ProceduralBoneMesh {
  std::string fma_id;
  std::string name;
  BoneMaterialKind material = BoneMaterialKind::CorticalBone;
  float hounsfield_units = 1350.0f;  // Cortical bone / cartilage / enamel HU modulated by age & ECM
  uint32_t represented_bone_count = 0u;  // Number of canonical adult bones represented by this mesh
  std::vector<float> positions;          // 3 * num_vertices (meters, Y-up, pelvis centered at Y=0)
  std::vector<float> normals;            // 3 * num_vertices unit outward normals
  std::vector<uint8_t> vertex_ao;        // Optional per-vertex baked cavity AO (0..255, empty if unused)
  std::vector<uint8_t> vertex_joint_id;    // Optional per-vertex primary kinematic RigJointId (0..19)
  std::vector<uint8_t> vertex_joint_id_b;  // Optional secondary RigJointId for smooth 2-bone soft-tissue LBS
  std::vector<float> vertex_joint_w_a;     // Optional primary joint blend weight [0..1] (empty = rigid 1-bone)
  std::vector<uint8_t> vertex_material;    // Optional per-vertex BoneMaterialKind override (empty = use `material`)
  std::vector<int8_t> vertex_fiber_oct;    // Optional 2*nv octahedral 3D anatomical fiber tangent (muscles/tendons)
  std::vector<float> vertex_uv;            // Optional 2*nv normalized [0..1] atlas UV coordinates (facial skin, optical eyes)
  std::vector<uint32_t> indices;         // 3 * num_triangles
  std::vector<HairCurveSeg> hair_curves;   // Optional native BVH cylindrical hair segments (empty for non-hair & WebGL2 morph)
  uint32_t hair_base_cap_tri_count = 0u;   // Leading scalp under-cap triangles preserved when `hair_curves` is active
};

/// Encodes a unit 3D anatomical fiber direction into 2-byte Cigolle octahedral `int8_t` (`[-127..+127]`, <0.5 deg error).
inline std::array<int8_t, 2> encode_oct_fiber_i8(float x, float y, float z) noexcept {
  const float l = std::sqrt(x * x + y * y + z * z);
  if (l < 1e-6f) return {0, 127};
  x /= l; y /= l; z /= l;
  const float inv_l1 = 1.0f / std::max(1e-6f, std::fabs(x) + std::fabs(y) + std::fabs(z));
  float ox = x * inv_l1, oy = y * inv_l1;
  if (z < 0.0f) {
    const float nx = (1.0f - std::fabs(oy)) * (ox >= 0.0f ? 1.0f : -1.0f);
    const float ny = (1.0f - std::fabs(ox)) * (oy >= 0.0f ? 1.0f : -1.0f);
    ox = nx; oy = ny;
  }
  return {static_cast<int8_t>(std::clamp(std::lround(ox * 127.0f), -127L, 127L)),
          static_cast<int8_t>(std::clamp(std::lround(oy * 127.0f), -127L, 127L))};
}

/// Decodes a 2-byte octahedral `int8_t` fiber tangent back into a unit 3D vector.
inline std::array<float, 3> decode_oct_fiber_i8(int8_t ex, int8_t ey) noexcept {
  float x = static_cast<float>(ex) / 127.0f;
  float y = static_cast<float>(ey) / 127.0f;
  float z = 1.0f - std::fabs(x) - std::fabs(y);
  if (z < 0.0f) {
    const float nx = (1.0f - std::fabs(y)) * (x >= 0.0f ? 1.0f : -1.0f);
    const float ny = (1.0f - std::fabs(x)) * (y >= 0.0f ? 1.0f : -1.0f);
    x = nx; y = ny;
  }
  const float l = std::sqrt(x * x + y * y + z * z);
  if (l < 1e-6f) return {0.0f, 1.0f, 0.0f};
  return {x / l, y / l, z / l};
}

struct SkeletalLandmarks {
  std::array<float, 3> obturator_r_center{0.040f, -0.068f, 0.034f};
  std::array<float, 3> iliac_fossa_r_center{0.115f, 0.036f, 0.000f};
  std::array<float, 3> inferior_ramus_r_mid{0.036f, -0.090f, 0.040f};
  std::array<float, 3> symphysis_center{0.0f, -0.058f, 0.064f};
  std::array<float, 3> lumbar_canal_l3{0.0f, 0.095f, -0.062f};
  std::array<float, 3> lumbar_canal_l4{0.0f, 0.062f, -0.065f};
  std::array<float, 3> foramen_magnum_center{0.0f, 0.595f, -0.018f};
  std::array<float, 3> zygomatic_arch_r_gap{0.060f, 0.650f, 0.012f};
  std::array<float, 3> scapula_blade_r_center{0.110f, 0.420f, -0.100f};
  std::array<float, 3> hand_r_center{0.240f, -0.080f, 0.020f};
  std::array<float, 3> foot_r_center{0.078f, -0.880f, 0.050f};
  float standing_floor_y = -0.91f;
  float cranial_vertex_y = 0.77f;
  float height_scale = 1.0f;
};

struct ProceduralSkeleton {
  SkeletonMorphometry morphometry{};
  SkeletalLandmarks landmarks{};
  std::vector<ProceduralBoneMesh> parts;
  uint32_t canonical_bones_synthesized = 0u;  // Target: 206 canonical adult bones (incl. 6 ossicles metadata)
  uint32_t teeth_synthesized = 0u;            // Target: 32 permanent adult teeth

  [[nodiscard]] size_t total_triangles() const noexcept;
  [[nodiscard]] size_t total_vertices() const noexcept;
};

struct SkeletonBuildOptions {
  bool include_pelvis_sacrum = true;
  bool include_spine_discs = true;
  bool include_ribcage = true;
  bool include_cranium_teeth = true;
  bool include_shoulder_girdle = true;
  bool include_upper_limbs = true;
  bool include_hands = true;
  bool include_lower_limbs = true;
  bool include_feet = true;

  // Voxel sizes in mm (brick-skipped Marching Tetrahedra keeps fine voxels fast!)
  float pelvis_voxel_mm = 2.8f;
  float vertebra_voxel_mm = 2.6f;
  float ribcage_voxel_mm = 3.2f;
  float cranium_voxel_mm = 2.6f;
  float teeth_voxel_mm = 1.6f;
  float limb_voxel_mm = 3.2f;
  float extremity_voxel_mm = 1.9f;  // Fine resolution for 27-bone hands & 26-bone feet
};

/// Synthesizes a complete 206-bone parametric 3D adult skeleton mesh directly from `BodyGenome`.
[[nodiscard]] ProceduralSkeleton build_procedural_skeleton(
    const BodyGenome& genome, const SkeletonBuildOptions& opts = SkeletonBuildOptions{});

/// Target selector for high-resolution single-bone / single-region osteology isolation.
enum class BoneIsolationTarget : uint32_t {
  PubicBoneRight = 0u,   // Isolated Os pubis (superior/inferior pubic rami + pubic body + symphyseal surface)
  IliumRight = 1u,       // Isolated Os ilium (iliac crest, wing, ASIS/AIIS/PSIS, greater sciatic notch)
  IschiumRight = 2u,     // Isolated Os ischii (ischial body, tuberosity, spine, ischial ramus)
  PelvisSacrum = 3u,     // Complete bilateral pelvic girdle + sacrum + coccyx + pubic symphysis
  SacrumCoccyx = 4u,     // Isolated fused sacrum (with 4 pairs sacral foramina) & coccyx
  AtlasC1 = 5u,          // Isolated C1 Atlas neural ring with transverse foramina
  AxisC2 = 6u,           // Isolated C2 Axis with odontoid process (dens)
  LumbarVertebraL4 = 7u, // Isolated L4 lumbar vertebra with pedicles, laminae & facet processes
  Sternum = 8u,          // Isolated 3-part sternum (manubrium, body, xiphoid)
  ThoracicCage = 9u,     // Complete 12-pair flat ribbon ribcage + sternum + hyaline costal cartilages
  CraniumMandible = 10u, // Sculpted cranium, mandible, 32 permanent enamel teeth & hyoid
  Mandible = 11u,        // Isolated mandible with condyles, coronoid processes & lower 16 teeth
  Hyoid = 12u,           // Isolated U-shaped hyoid bone
  ScapulaRight = 13u,    // Isolated right scapula (blade, spine, acromion, coracoid, glenoid cavity)
  ClavicleRight = 14u,   // Isolated right S-curved clavicle
  HumerusRight = 15u,    // Isolated right humerus (head, tubercles, epicondyles, trochlea/capitulum)
  ForearmRight = 16u,    // Isolated right radius & ulna (olecranon, radial head, styloids)
  HandRight27 = 17u,     // Isolated 27-bone articulated right hand (8 carpals, 5 metacarpals, 14 phalanges)
  FemurRight = 18u,      // Isolated right femur (head, neck, trochanters, condyles, intercondylar notch)
  PatellaRight = 19u,    // Isolated right patella sesamoid kneecap
  LowerLegRight = 20u,   // Isolated right tibia & fibula (plateau, crest, ankle mortise malleoli)
  FootRight26 = 21u,     // Isolated 26-bone articulated right foot (Wave 2 PedalRaySpec calibrated)
  FullSkeleton206 = 22u, // Complete 206-bone + 32-tooth adult skeleton
  // Complete 22-bone individual skull isolation + 6 middle-ear ossicles + axial/appendicular sub-isolations
  FrontalBone = 23u,
  ParietalRight = 24u,
  TemporalRight = 25u,
  OccipitalBone = 26u,
  SphenoidBone = 27u,
  EthmoidBone = 28u,
  MaxillaRight = 29u,
  ZygomaticRight = 30u,
  NasalBones = 31u,
  LacrimalRight = 32u,
  PalatineRight = 33u,
  InferiorNasalConchaRight = 34u,
  VomerBone = 35u,
  AuditoryOssiclesRight = 36u, // Real 125 um OpenEar Malleus + Incus + Stapes articulated chain
  Coccyx = 37u,                // Isolated 4-segment Co1-Co4 coccyx (PMID:23192732)
  CervicalSpineC1C7 = 38u,     // Isolated C1-C7 cervical spine + 6 discs
  ThoracicSpineT1T12 = 39u,    // Isolated T1-T12 thoracic spine + 12 discs
  RadiusRight = 40u,           // Isolated right radius with endosteal medullary canal
  UlnaRight = 41u,             // Isolated right ulna with endosteal medullary canal
  TibiaRight = 42u,            // Isolated right tibia with endosteal medullary canal
  FibulaRight = 43u,           // Isolated right fibula
  FemurRightOsteosarcoma = 44u,// Isolated right femur with distal metaphyseal osteosarcoma (sunburst + Codman)
  TemporalPetrousMicroRight = 45u, // 125 um micro-surgical right petrous temporal pyramid + OpenEar canals/nerves/sinus
  CranialBaseCanals = 46u,         // Complete endocranial skull base (Anterior/Middle/Posterior fossae + 25+ canals)
  MolarCariesSpecimen = 47u,       // High-res multi-layer mandibular 1st molar (FDI 46) with ICDAS 1-6 caries & pulp/roots
  FemurProximalTrabecular = 48u,   // Proximal right femur with Wolff's law trabecular arches, Ward's triangle & nutrient canal
  KneeJointRight = 49u,            // Articulated right knee complex (Femur + Patella + Medial/Lateral Menisci + Tibia + Fibula)
  TriquetrumRight = 50u,           // Isolated right Os triquetrum (pyramidal/triangular wrist carpal bone, FMA:23721)
  VertebraL4Internal = 51u,        // Hemisected L4 lumbar vertebra exposing Wolff's-law trabeculae, marrow, basivertebral canal & disc
};

/// Synthesizes an isolated, origin-centered high-resolution 3D mesh for a single bone or region.
[[nodiscard]] ProceduralSkeleton build_isolated_bone(
    const BodyGenome& genome, BoneIsolationTarget target, float voxel_mm = 2.0f);

/// Ray-casts against all bones in `skel` (returns true on hit and closest `t` in meters).
[[nodiscard]] bool raycast_skeleton(
    const ProceduralSkeleton& skel, const std::array<float, 3>& origin,
    const std::array<float, 3>& dir, float t_min, float t_max, float* t_out = nullptr) noexcept;

/// Verifies mathematically via 3D ray-casting that the generated 3D meshes have genuinely open
/// apertures (pelvic inlet, bilateral obturator foramina, lumbar vertebral canal, foramen magnum,
/// zygomatic temporal arches) and solid continuous anatomy (iliac wings, inferior rami, scapulae,
/// pubic symphysis, hands, feet, and complete 206-bone + 32-tooth coverage).
struct ApertureCheckReport {
  bool pelvic_inlet_open = false;
  bool left_obturator_open = false;
  bool right_obturator_open = false;
  bool iliac_wing_solid = false;
  bool inferior_ramus_closed = false;
  bool lumbar_canal_open = false;
  bool foramen_magnum_open = false;
  bool zygomatic_arch_open = false;
  bool scapula_blade_solid = false;
  bool bone_rim_confirmed = false;
  bool full_206_bone_inventory = false;

  [[nodiscard]] bool all_passed() const noexcept {
    return pelvic_inlet_open && left_obturator_open && right_obturator_open &&
           iliac_wing_solid && inferior_ramus_closed && lumbar_canal_open &&
           foramen_magnum_open && zygomatic_arch_open && scapula_blade_solid &&
           bone_rim_confirmed && full_206_bone_inventory;
  }
};

[[nodiscard]] ApertureCheckReport verify_skeleton_3d_apertures(const ProceduralSkeleton& skel) noexcept;

/// Exports combined procedural skeleton to standard Wavefront `.obj` with material groups.
bool export_skeleton_obj(const ProceduralSkeleton& skel, const std::string& path);

struct XRayViewConfig {
  uint32_t width = 640u;
  uint32_t height = 640u;
  std::array<float, 3> region_min{-0.36f, -0.96f, -0.22f};
  std::array<float, 3> region_max{ 0.36f,  0.84f,  0.22f};
  bool lateral_view = false;        // false = AP radiograph (+Z -> -Z), true = Lateral (+X -> -X)
  float kvp_softness = 1.0f;        // Higher kVp penetrates more bone
  float exposure = 1.15f;
};

/// Synthesizes a physically based Beer-Lambert Digital X-Ray Radiograph (DRR) directly from
/// the complete 206-bone procedural adult skeleton SDF & Hounsfield Units (returns RGBA8 bytes).
[[nodiscard]] std::vector<uint8_t> render_synthetic_skeleton_xray(
    const BodyGenome& genome, const XRayViewConfig& cfg, double* mean_bone_attenuation_out = nullptr);

}  // namespace bs::anatomy
