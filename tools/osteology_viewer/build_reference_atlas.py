#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Generate the canonical 206-bone + 32-tooth adult osteology reference atlas JSON.

Links every bone entry to:
  - FMA (Foundational Model of Anatomy) and Terminologia Anatomica Latin names
  - Procedural isolation target key (`BoneIsolationTarget` in `bs_anatomy`)
  - Wikipedia osteology article (which embeds open CC-BY-SA BodyParts3D reference plates)
  - Wikimedia Commons BodyParts3D / Anatomography 3D reference model search URL
  - Real peer-reviewed PMC / DOI references verified in `research/manifests/corpus_index.jsonl`
"""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote


def wiki(slug: str) -> str:
    return f"https://en.wikipedia.org/wiki/{slug}"


def bp3d_commons(query: str) -> str:
    return (
        "https://commons.wikimedia.org/w/index.php?search="
        + quote(f"{query} BodyParts3D")
        + "&title=Special:MediaSearch&type=image"
    )


def pmc(pmcid: str, doi: str, title: str) -> dict[str, str]:
    url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/" if pmcid else f"https://doi.org/{doi}"
    return {"pmcid": pmcid, "doi": doi, "title": title, "url": url}


def pubmed(pmid: str, title: str) -> dict[str, str]:
    return {"pmcid": f"PMID:{pmid}", "doi": "", "title": title, "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"}


# Real verified references grounded directly in body-simulator's curated corpus (Waves 1-4)
P_PUBIC = [
    pmc("PMC12967697", "10.1111/1556-4029.70240", "Lifestyle variables and skeletal age estimation at the pubic symphysis (2026)"),
    pmc("", "10.1002/ajpa.22213", "Evaluation of the Suchey-Brooks pubic symphysis age estimation method (2013)"),
    pmc("PMC11938640", "10.1186/s13018-025-05718-y", "Impact of periacetabular osteotomy on bony birth canal morphometry (2025)"),
]
P_PELVIS = [
    pmc("PMC11938640", "10.1186/s13018-025-05718-y", "Impact of periacetabular osteotomy on bony birth canal morphometry (2025)"),
    pmc("PMC2918416", "10.1001/jama.300.11.1311", "Prevalence of symptomatic pelvic floor disorders in adult women (2008)"),
    pmc("PMC13641948", "10.1098/rsif.2026.0555", "Sex-specific bilateral stance hip-pelvis biomechanical modes (2026)"),
]
P_SACRUM = [
    pmc("PMC5678249", "10.4103/0366-6999.217080", "Sacroiliac morphology and percutaneous screw corridor geometry (2017)"),
    pmc("PMC12969546", "10.1111/papr.70138", "Lumbosacral transitional vertebra transverse process morphometry (2026)"),
]
P_SPINE = [
    pmc("PMC13030672", "10.3390/tomography12030040", "CT morphometry of adult lumbar pedicle widths L1-L5 (2026)"),
    pmc("PMC13162009", "10.13107/jocr.2026.v16.i05.7298", "Vertebral pedicle isthmus transverse diameter analysis (2026)"),
    pmc("PMC13782151", "10.1007/s00256-026-05381-2", "Cervical spine dual-echo Dixon bone marrow fat fraction (2026)"),
    pmc("PMC13394184", "10.1113/ep091745", "Spinal unloading stature elongation under buoyancy/microgravity (2026)"),
]
P_THORAX = [
    pmc("PMC13493582", "10.3389/fbioe.2026.1872352", "Statistical shape model of the human sternum with cortical thickness (2026)"),
    pmc("PMC12711741", "10.3389/fbioe.2025.1704069", "Experimental and numerical thoracic ribcage biomechanics (2025)"),
]
P_CRANIUM = [
    pmc("PMC13099454", "10.1016/j.jtumed.2026.03.014", "Ethmoid crista galli and anterior cranial fossa CT morphometry (2026)"),
    pmc("PMC9554718", "10.1098/rsbl.2022.0211", "Sexual dimorphism of adult bizygomatic arch width (2022)"),
    pmc("PMC13641206", "10.1167/tvst.15.9.22", "Adult orbital cavity area morphometry in healthy controls (2026)"),
]
P_MANDIBLE = [
    pmc("PMC11021802", "10.1002/ece3.11236", "3D diffeomorphic shape variation of the human mandible (2024)"),
    pmc("", "10.5603/fm.2013.0048", "The mandible and its foramen: anatomy and clinical morphometry (2013)"),
]
P_TEETH = [
    pmc("PMC13519411", "10.6026/973206300222905", "Alveolar bone and dental root structural mechanics (2026)"),
    pmc("PMC9840984", "10.1186/s40510-022-00453-0", "3D orthodontic dental arch and tooth movement mechanics (2023)"),
]
P_HYOID = [
    pmc("PMC13791775", "10.1186/s12903-026-09426-9", "Craniofacial morphology and hyoid bone position across head posture (2026)"),
]
P_SCAPULA = [
    pmc("PMC13881394", "10.5115/acb.25.321", "Systematic review of suprascapular morphology and notch variants (2026)"),
]
P_UPPER_LIMB = [
    pmc("PMC13760022", "10.7759/cureus.117885", "First carpometacarpal joint and trapezium biomechanics (2026)"),
    pmc("PMC13864108", "", "Arthrodesis mechanics of the first carpometacarpal joint (2026)"),
]
P_FEMUR = [
    pmc("PMC13811576", "10.1002/jeo2.71001", "Sex-based differences in proximal femoral landmark distances (2026)"),
    pmc("PMC13034673", "10.1093/jbmr/zjaf173", "Cortical bone microstructure of the adult human femur (2026)"),
    pmc("PMC13860019", "10.3390/ma19234959", "Structural response of human femur bone under trauma loading (2026)"),
]
P_LOWER_LEG = [
    pmc("PMC13830475", "10.1007/s00276-026-04085-5", "Morphological evaluation of tibial medullary cavity via SSM (2026)"),
    pmc("PMC13322087", "10.1002/mco2.70834", "Global epidemiology of adult knee joint osteoarthritis (2026)"),
]
P_FOOT = [
    pmc("PMC12879524", "10.1002/ajpa.70212", "Adult first pedal ray angle, parity, and relaxin arch morphometry (2026)"),
    pmc("PMC13706679", "10.1590/1516-3180.2026.3687.22072026", "Morphometric characteristics and variations of the human talus (2026)"),
    pmc("PMC4847902", "10.1371/journal.pone.0154435", "Finite element analysis of calcaneus and talus impact mechanics (2016)"),
]


def entry(
    bone_id: str,
    name: str,
    latin: str,
    fma: str,
    division: str,
    region: str,
    count: int,
    mesh_key: str,
    wiki_slug: str,
    bp3d_query: str,
    landmarks: list[str],
    papers: list[dict[str, str]],
    note: str = "",
) -> dict:
    return {
        "bone_id": bone_id,
        "name": name,
        "latin_name": latin,
        "fma_id": fma,
        "division": division,
        "region": region,
        "canonical_count": count,
        "isolation_mesh_key": mesh_key,
        "wikipedia_url": wiki(wiki_slug),
        "bodyparts3d_reference_url": bp3d_commons(bp3d_query),
        "landmarks": landmarks,
        "curated_papers": papers,
        "notes": note,
    }


def build_atlas() -> dict:
    # Exact canonical 206 adult bones (80 Axial + 126 Appendicular) + 32 teeth & cartilages
    bones = [
        # --- PELVIC GIRDLE & SACRUM (featured right near top for direct Os pubis inspection!) ---
        entry(
            "os_pubis", "Pubic bone (Os pubis - pelvic component)", "Os pubis", "FMA:16595",
            "Appendicular (Pelvic component)", "Pelvis", 0, "PubicBoneRight",
            "Pubis_(bone)", "Pubis bone",
            ["Pubic body", "Symphyseal articular surface", "Pubic crest", "Pubic tubercle",
             "Superior pubic ramus", "Pectineal line (pecten pubis)", "Iliopubic eminence",
             "Inferior pubic ramus", "Obturator groove & anteromedial obturator margin"],
            P_PUBIC,
            "Anterior-inferior ossification component of the fused adult hip bone (os coxae). Isolated at 1.3 mm SDF resolution for direct 1-to-1 validation."
        ),
        entry(
            "os_ilium", "Ilium (Os ilium - pelvic component)", "Os ilium", "FMA:16589",
            "Appendicular (Pelvic component)", "Pelvis", 0, "IliumRight",
            "Ilium_(bone)", "Ilium bone",
            ["Iliac crest", "Iliac fossa (concave wing)", "ASIS", "AIIS", "PSIS", "PIIS",
             "Arcuate line", "Auricular sacroiliac surface", "Greater sciatic notch"],
            P_PELVIS,
            "Superior fan-shaped wing of the fused adult hip bone (os coxae)."
        ),
        entry(
            "os_ischii", "Ischium (Os ischii - pelvic component)", "Os ischii", "FMA:16592",
            "Appendicular (Pelvic component)", "Pelvis", 0, "IschiumRight",
            "Ischium", "Ischium bone",
            ["Ischial body", "Ischial tuberosity", "Ischial spine", "Lesser sciatic notch",
             "Ischial ramus", "Posterior acetabular contribution"],
            P_PELVIS,
            "Posteroinferior weight-bearing component of the fused adult hip bone (os coxae)."
        ),
        entry(
            "os_coxae", "Hip bone (Os coxae, left & right)", "Os coxae", "FMA:16585",
            "Appendicular", "Pelvis", 2, "PelvisSacrum",
            "Hip_bone", "Hip bone pelvis",
            ["Fused ilium + ischium + pubis", "Acetabulum", "Twin open obturator foramina",
             "Dimorphic subpubic arch (90 deg F / 70 deg M)", "True pelvic inlet & outlet"],
            P_PELVIS,
            "Counts as 2 canonical adult bones (left and right os coxae); inspect ilium, ischium, and pubis individually via entries above."
        ),
        entry(
            "sacrum", "Sacrum", "Os sacrum", "FMA:16202",
            "Axial", "Pelvis", 1, "SacrumCoccyx",
            "Sacrum", "Sacrum",
            ["Sacral promontory", "Sacral alae", "Four pairs pelvic/dorsal sacral foramina",
             "Median sacral crest", "Sacroiliac auricular surfaces"],
            P_SACRUM,
        ),
        entry(
            "coccyx", "Coccyx (Tailbone)", "Os coccygis", "FMA:20225",
            "Axial", "Pelvis", 1, "Coccyx",
            "Coccyx", "Coccyx",
            ["Coccygeal cornua", "Fused rudimentary coccygeal segments Co1-Co4"],
            P_SACRUM,
        ),

        # --- CRANIUM, FACE, AUDITORY OSSICLES, HYOID & 32 TEETH (29 bones + 32 teeth) ---
        entry("frontal", "Frontal bone", "Os frontale", "FMA:52734", "Axial", "Cranium", 1, "FrontalBone",
              "Frontal_bone", "Frontal bone", ["Frontal squama", "Glabella", "Supraorbital margin & brow arch", "Coronal suture"], P_CRANIUM),
        entry("parietal", "Parietal bones (left & right)", "Os parietale", "FMA:9613", "Axial", "Cranium", 2, "ParietalRight",
              "Parietal_bone", "Parietal bone", ["Parietal eminence", "Sagittal suture", "Coronal & lambdoid sutures"], P_CRANIUM),
        entry("occipital", "Occipital bone", "Os occipitale", "FMA:52735", "Axial", "Cranium", 1, "OccipitalBone",
              "Occipital_bone", "Occipital bone", ["Open foramen magnum", "Occipital condyles", "External occipital protuberance", "Lambdoid suture"], P_CRANIUM),
        entry("temporal", "Temporal bones (left & right)", "Os temporale", "FMA:52737", "Axial", "Cranium", 2, "TemporalRight",
              "Temporal_bone", "Temporal bone", ["Squamous part", "Zygomatic process", "External acoustic meatus", "Mastoid process", "Mandibular TMJ fossa"], P_CRANIUM),
        entry("sphenoid", "Sphenoid bone", "Os sphenoidale", "FMA:52736", "Axial", "Cranium", 1, "SphenoidBone",
              "Sphenoid_bone", "Sphenoid bone", ["Greater & lesser wings", "Optic canal", "Sella turcica", "Pterygoid processes"], P_CRANIUM),
        entry("ethmoid", "Ethmoid bone", "Os ethmoidale", "FMA:52740", "Axial", "Cranium", 1, "EthmoidBone",
              "Ethmoid_bone", "Ethmoid bone", ["Crista galli", "Cribriform plate", "Perpendicular plate (upper nasal septum)"], P_CRANIUM),
        entry("maxilla", "Maxillae (left & right)", "Maxilla", "FMA:9711", "Axial", "Cranium", 2, "MaxillaRight",
              "Maxilla", "Maxilla", ["Alveolar process (16 upper tooth sockets)", "Piriform nasal margin", "Anterior nasal spine", "Infraorbital rim"], P_CRANIUM),
        entry("mandible", "Mandible (Lower jaw)", "Mandibula", "FMA:52748", "Axial", "Cranium", 1, "Mandible",
              "Mandible", "Mandible", ["Mental protuberance (chin)", "Mandibular body & alveolar arch", "Gonial angle", "Ramus", "Coronoid process", "Mandibular notch", "TMJ condyle"], P_MANDIBLE),
        entry("zygomatic", "Zygomatic bones (Cheekbones, L & R)", "Os zygomaticum", "FMA:52747", "Axial", "Cranium", 2, "ZygomaticRight",
              "Zygomatic_bone", "Zygomatic bone", ["Malar eminence", "Lateral orbital rim", "Open zygomatic arch temporal passage"], P_CRANIUM),
        entry("nasal", "Nasal bones (left & right)", "Os nasale", "FMA:52745", "Axial", "Cranium", 2, "NasalBones",
              "Nasal_bone", "Nasal bone", ["Nasal bridge", "Nasion", "Superior piriform margin"], P_CRANIUM),
        entry("lacrimal", "Lacrimal bones (left & right)", "Os lacrimale", "FMA:52741", "Axial", "Cranium", 2, "LacrimalRight",
              "Lacrimal_bone", "Lacrimal bone", ["Medial orbital wall", "Lacrimal fossa"], P_CRANIUM),
        entry("palatine", "Palatine bones (left & right)", "Os palatinum", "FMA:52744", "Axial", "Cranium", 2, "PalatineRight",
              "Palatine_bone", "Palatine bone", ["Posterior hard palate", "Horizontal & perpendicular plates"], P_CRANIUM),
        entry("inferior_nasal_concha", "Inferior nasal conchae (L & R)", "Concha nasalis inferior", "FMA:54736", "Axial", "Cranium", 2, "InferiorNasalConchaRight",
              "Inferior_nasal_concha", "Inferior nasal concha", ["Lateral nasal cavity wall"], P_CRANIUM),
        entry("vomer", "Vomer (Nasal septum)", "Vomer", "FMA:9710", "Axial", "Cranium", 1, "VomerBone",
              "Vomer", "Vomer bone", ["Inferior-posterior bony nasal septum inside piriform aperture"], P_CRANIUM),
        entry("auditory_ossicles", "Auditory ossicles (Malleus, Incus, Stapes x2)", "Ossicula auditus", "FMA:52750", "Axial", "Cranium", 6, "AuditoryOssiclesRight",
              "Ossicles", "Auditory ossicles", ["Malleus (2)", "Incus (2)", "Stapes (2) inside petrous temporal middle ear"], P_CRANIUM,
              "Real 125 um OpenEar micro-CT Malleus, Incus, and Stapes seated inside the petrous temporal cavity."),
        entry("hyoid", "Hyoid bone", "Os hyoideum", "FMA:52749", "Axial", "Neck", 1, "Hyoid",
              "Hyoid_bone", "Hyoid bone", ["Anterior U-shaped body", "Greater horns (cornua majora)", "Suspended at C3-C4"], P_HYOID),
        entry("permanent_teeth_32", "Permanent adult teeth (32 individual crowns)", "Dentes permanentes", "FMA:12516", "Dental (Non-bone)", "Cranium", 0, "CraniumMandible",
              "Human_tooth", "Human teeth", ["8 incisors", "4 canines", "8 premolars", "12 molars", "Physiological overjet", "2800 HU DentalEnamel"], P_TEETH,
              "Not counted in the 206 skeletal bones; modeled as 32 distinct glossy enamel crowns."),

        # --- VERTEBRAL COLUMN (24 articulating vertebrae C1-L5) ---
        entry("atlas_c1", "Atlas (C1 cervical vertebra)", "Atlas (Vertebra cervicalis I)", "FMA:13072", "Axial", "Spine", 1, "AtlasC1",
              "Atlas_(anatomy)", "Atlas C1 vertebra", ["Ring-shaped arch (no vertebral body)", "Lateral masses", "Open central neural canal", "Transverse foramina"], P_SPINE),
        entry("axis_c2", "Axis (C2 cervical vertebra)", "Axis (Vertebra cervicalis II)", "FMA:13073", "Axial", "Spine", 1, "AxisC2",
              "Axis_(anatomy)", "Axis C2 vertebra", ["Odontoid process (dens)", "Superior articular facets", "Transverse foramina", "Bifid spinous process"], P_SPINE),
        entry("cervical_c3_c7", "Cervical vertebrae C3-C7", "Vertebrae cervicales III-VII", "FMA:13074", "Axial", "Spine", 5, "CervicalSpineC1C7",
              "Cervical_vertebrae", "Cervical vertebrae", ["Cervical lordosis", "Transverse foramina (C3-C6)", "C7 vertebra prominens", "Open spinal canal"], P_SPINE),
        entry("thoracic_t1_t12", "Thoracic vertebrae T1-T12", "Vertebrae thoracicae I-XII", "FMA:9139", "Axial", "Spine", 12, "ThoracicSpineT1T12",
              "Thoracic_vertebrae", "Thoracic vertebrae", ["Thoracic kyphosis", "Costovertebral articulations", "Steep downward-overlapping spinous processes", "Zygapophyseal facets"], P_SPINE),
        entry("lumbar_l1_l5", "Lumbar vertebrae L1-L5 (L4 isolated hero)", "Vertebrae lumbales I-V", "FMA:13076", "Axial", "Spine", 5, "LumbarVertebraL4",
              "Lumbar_vertebrae", "Lumbar vertebra", ["Waisted flat-endplate bodies", "CT-calibrated pedicles", "Laminae & broad spinous processes", "Open lordotic lumbar canal"], P_SPINE),
        entry("vertebra_l4_internal", "Lumbar Vertebra L4 (Internal Trabeculae & Disc Cutaway)", "Vertebra lumbalis IV (Sectio)", "FMA:13076", "Axial", "Spine", 0, "VertebraL4Internal",
              "Lumbar_vertebrae", "Lumbar vertebra cross-section", [
                  "Hemisected cortical shell exposing internal spongiosa architecture (morph=1)",
                  "Wolff's law vertical compressive pillars & horizontal tensile cross-struts (age/osteoporosis remodeling)",
                  "Y-shaped Canalis basivertebralis venous plexus & red hematopoietic marrow core",
                  "Cutaway concentric Annulus fibrosus lamellae + hydrated Nucleus pulposus core + cauda equina",
              ], P_SPINE),

        # --- THORACIC CAGE (25 bones + 20 hyaline costal cartilages) ---
        entry("sternum", "Sternum (Breastbone)", "Sternum", "FMA:7485", "Axial", "Thorax", 1, "Sternum",
              "Sternum", "Sternum", ["Manubrium with jugular & clavicular notches", "Sternal angle (Angle of Louis)", "Segmented body", "Xiphoid process"], P_THORAX),
        entry("ribs_true_1_7", "True ribs (Pairs 1-7, 14 bones)", "Costae verae I-VII", "FMA:7574", "Axial", "Thorax", 14, "ThoracicCage",
              "Rib_cage", "Human rib cage", ["Flat ribbon-section bony arches", "Costovertebral heads", "Direct hyaline costal cartilage links to sternum"], P_THORAX),
        entry("ribs_false_8_10", "False ribs (Pairs 8-10, 6 bones)", "Costae spuriae VIII-X", "FMA:8411", "Axial", "Thorax", 6, "ThoracicCage",
              "Rib_cage", "Human rib cage", ["Anterior costal arch / costal margin cartilage joining 7th costal cartilage"], P_THORAX),
        entry("ribs_floating_11_12", "Floating ribs (Pairs 11-12, 4 bones)", "Costae fluctuantes XI-XII", "FMA:8444", "Axial", "Thorax", 4, "ThoracicCage",
              "Rib_cage", "Floating rib", ["Short free-ending posterolateral bony arcs"], P_THORAX),

        # --- PECTORAL GIRDLE & UPPER LIMBS (64 bones) ---
        entry("scapula", "Scapulae (Shoulder blades, L & R)", "Scapula", "FMA:13394", "Appendicular", "Shoulder", 2, "ScapulaRight",
              "Scapula", "Scapula", ["Watertight concave subscapular blade", "Scapular spine", "Overhanging acromion", "Coracoid process", "Glenoid fossa cavity", "Inferior angle"], P_SCAPULA),
        entry("clavicle", "Clavicles (Collarbones, L & R)", "Clavicula", "FMA:13321", "Appendicular", "Shoulder", 2, "ClavicleRight",
              "Clavicle", "Clavicle", ["Double anatomical S-curve", "Sternal end", "Flattened acromial end"], P_SCAPULA),
        entry("humerus", "Humeri (Upper arm bones, L & R)", "Humerus", "FMA:13303", "Appendicular", "Upper Limb", 2, "HumerusRight",
              "Humerus", "Humerus", ["Humeral head", "Greater & lesser tubercles", "Deltoid tuberosity", "Medial & lateral epicondyles", "Trochlea & capitulum", "Olecranon fossa"], P_UPPER_LIMB),
        entry("radius", "Radii (Lateral forearm bones, L & R)", "Radius", "FMA:23463", "Appendicular", "Upper Limb", 2, "RadiusRight",
              "Radius_(bone)", "Radius bone", ["Disc-shaped radial head", "Radial tuberosity", "Bowed shaft", "Broad distal wrist flare & radial styloid"], P_UPPER_LIMB),
        entry("ulna", "Ulnae (Medial forearm bones, L & R)", "Ulna", "FMA:23466", "Appendicular", "Upper Limb", 2, "UlnaRight",
              "Ulna", "Ulna", ["Hooked olecranon process", "Trochlear notch", "Coronoid process", "Distal ulnar head & styloid"], P_UPPER_LIMB),
        entry("carpals", "Carpal bones (8 per wrist x2 = 16 bones)", "Ossa carpi", "FMA:23889", "Appendicular", "Hand", 16, "HandRight27",
              "Carpal_bones", "Carpal bones", ["Proximal: Scaphoid, Lunate, Triquetrum, Pisiform", "Distal: Trapezium, Trapezoid, Capitate, Hamate", "Concave palmar carpal tunnel"], P_UPPER_LIMB),
        entry("triquetrum", "Triquetral / Pyramidal Bone (Isolated Carpal Hero)", "Os triquetrum (Os pyramidale)", "FMA:23721", "Appendicular", "Hand", 0, "TriquetrumRight",
              "Triquetral_bone", "Triquetral bone", [
                  "Pyramidal 3-sided proximal-row carpal bone (ulnar apex, radial lunate base)",
                  "Oval palmar articular facet for the Pisiform bone",
                  "Helicoidal distolateral articular facet for the Hamate & rough dorsal Crista triquetri",
              ], P_UPPER_LIMB),
        entry("metacarpals", "Metacarpal bones (5 per hand x2 = 10 bones)", "Ossa metacarpi I-V", "FMA:23914", "Appendicular", "Hand", 10, "HandRight27",
              "Metacarpal_bones", "Metacarpal bones", ["Opposed 1st thumb metacarpal", "2nd-5th waisted shafts with rounded knuckle heads"], P_UPPER_LIMB),
        entry("manual_phalanges", "Manual phalanges (14 per hand x2 = 28 bones)", "Phalanges manus", "FMA:23915", "Appendicular", "Hand", 28, "HandRight27",
              "Phalanx_bone", "Phalanges of the hand", ["Thumb: proximal + distal (2)", "Digits 2-5: proximal + middle + distal (12)", "Crisp MCP/PIP/DIP joint spaces"], P_UPPER_LIMB),

        # --- LOWER LIMBS & FEET (60 bones) ---
        entry("femur", "Femora (Thigh bones, L & R)", "Femur", "FMA:9611", "Appendicular", "Lower Limb", 2, "FemurRight",
              "Femur", "Femur", ["Femoral head seated in acetabulum", "126-128 deg femoral neck", "Greater & lesser trochanters", "Anteriorly bowed shaft", "Medial/lateral condyles, epicondyles, popliteal groove & butterfly trochlea"], P_FEMUR),
        entry("knee_joint", "Knee Joint Complex (Articulated + Menisci)", "Articulatio genus", "FMA:35175", "Appendicular", "Lower Limb", 0, "KneeJointRight",
              "Knee", "Human knee joint", [
                  "Calibrated +4.0 mm healthy adult tibiofemoral joint space (thins with age & OA)",
                  "C-shaped Medial Meniscus (FMA:44622) & O/C-shaped Lateral Meniscus (FMA:44623) wedge fibrocartilage (PMID:38725543)",
                  "Butterfly-arched femoral trochlear cartilage & bare cortical intercondylar fossa",
                  "Wiberg Type II patellar facets, tibial intercondylar spines (PMID:43085067), Gerdy's tubercle & fibular styloid apex (PTFJ)",
              ], P_LOWER_LEG + [
                  pubmed("38725543", "3D morphometric dimensions of adult medial and lateral knee menisci"),
                  pubmed("36687326", "Adult meniscal cross-sectional wedge thickness and horn attachment anatomy"),
                  pubmed("43101480", "Meta-analysis of adult patellar morphometry and Wiberg facet classification"),
                  pubmed("42654456", "Tibiofemoral standing joint space width norms and aging trajectories"),
              ]),
        entry("patella", "Patellae (Kneecaps, L & R)", "Patella", "FMA:24485", "Appendicular", "Lower Limb", 2, "PatellaRight",
              "Patella", "Patella", ["Broad adult sesamoid shield (PMID:43101480)", "Vertical anterior quadriceps striae", "Wiberg Type II medial/lateral posterior articular facets & median ridge"],
              P_LOWER_LEG + [pubmed("43101480", "Meta-analysis of adult patellar morphometry and Wiberg facet classification")]),
        entry("tibia", "Tibiae (Shinbones, L & R)", "Tibia", "FMA:24476", "Appendicular", "Lower Limb", 2, "TibiaRight",
              "Tibia", "Tibia", ["Broad flattened tibial plateau", "Tibial tuberosity", "Sharp anterior shin crest", "Distal tibial plafond & medial malleolus"], P_LOWER_LEG),
        entry("fibula", "Fibulae (Lateral lower leg bones, L & R)", "Fibula", "FMA:24479", "Appendicular", "Lower Limb", 2, "FibulaRight",
              "Fibula", "Fibula", ["Fibular head & continuous neck", "Slender lateral shaft", "Distal lateral malleolus framing ankle mortise"], P_LOWER_LEG),
        entry("tarsals", "Tarsal bones (7 per foot x2 = 14 bones)", "Ossa tarsi", "FMA:24486", "Appendicular", "Foot", 14, "FootRight26",
              "Tarsus_(skeleton)", "Tarsal bones", ["Talus in ankle mortise", "Calcaneus heel & sustentaculum tali", "Navicular", "Cuboid", "Medial/Intermediate/Lateral Cuneiforms", "Relaxin-modulated medial arch"], P_FOOT),
        entry("metatarsals", "Metatarsal bones (5 per foot x2 = 10 bones)", "Ossa metatarsi I-V", "FMA:24502", "Appendicular", "Foot", 10, "FootRight26",
              "Metatarsal_bones", "Metatarsal bones", ["1st ray splayed by curated Wave 2 first_ray_angle_deg (8.64-10.44 deg)", "5th metatarsal styloid tuberosity"], P_FOOT),
        entry("pedal_phalanges", "Pedal phalanges (14 per foot x2 = 28 bones)", "Phalanges pedis", "FMA:24503", "Appendicular", "Foot", 28, "FootRight26",
              "Phalanx_bone", "Phalanges of the foot", ["Hallux: 2 stout phalanges", "Toes 2-5: 3 articulated phalanges each with crisp MTP/IP spaces"], P_FOOT),
    ]

    total_bones = sum(b["canonical_count"] for b in bones)
    assert total_bones == 206, f"Expected exact 206 canonical adult bones, got {total_bones}"

    return {
        "schema_version": "1.0.0",
        "age_scope": "adult_only_18_to_95",
        "canonical_bone_total": total_bones,
        "permanent_teeth_total": 32,
        "open_reference_atlas_attribution": {
            "name": "BodyParts3D / Anatomography (Database Center for Life Science, DBCLS)",
            "license": "CC-BY-SA-2.1-JP / Wikimedia Commons",
            "portal_url": "https://lifesciencedb.jp/bp3d/",
        },
        "bones": bones,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    out_path = root / "research" / "osteology_206_reference_atlas.json"
    atlas = build_atlas()
    out_path.write_text(json.dumps(atlas, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(atlas['bones'])} entries, exact {atlas['canonical_bone_total']} canonical adult bones + {atlas['permanent_teeth_total']} teeth)")


if __name__ == "__main__":
    main()
