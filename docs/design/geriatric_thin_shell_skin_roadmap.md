# Geriatric 90y SOTA & Thin-Shell Cutaneous Physics Roadmap (Phases G1-G5)

This document defines the multi-phase biomechanical and rendering roadmap for physically authentic
aged adult human anatomy (65-95 years), transitioning from analytical displacement approximations
to real retaining-ligament-anchored thin-shell cutaneous draping, skeletal resorption, biological
asymmetry, and 3D dermatoporosis.

## Phases

1. **Phase G1 (`src/anatomy/skin_thin_shell_xpbd.h/.cpp`)**:
   - Extended Position-Based Dynamics (XPBD) thin-shell cutaneous membrane solver over live
     bone/muscle/SAT substrates.
   - Peer-reviewed anatomical retaining-ligament pin map (clavicle, sternum, inframammary crease,
     ASIS/iliac crest, Scarpa/inguinal fascia, linea alba, C7-L5 midline, patellar retinaculum,
     anterior tibial crest, wrist/ankle retinacula).
   - Age- and ECM-coupled (`elastin_factor`, `collagen_I_factor`) redundant cutaneous rest-area
     expansion (`+6%..+22%`), thickness-cubed dihedral bending compliance, gravity (`9.81 m/s^2`),
     unilateral substrate non-penetration, 3D spatial-hash self-collision, non-mirror L/R asymmetry,
     and optional 1-level Loop subdivision (`4x` triangles) for studio offline high-res draping.
2. **Phase G2 (`src/anatomy/face_head_system.cpp`, `src/render/procedural_skin_maps.cpp`)**:
   - Shaw & Kahn craniofacial skeletal resorption: orbital aperture enlargement & senile
     enophthalmos (`-2.4 mm`), maxillary/mandibular alveolar height loss (`-3.2 mm`), asymmetric
     blepharochalasis & jowls, full-face cross-hatched cheek/preauricular/perioral/neck rhytids,
     corneal `arcus senilis`, and uniform pearlescent silver graying.
3. **Phase G3 (`src/anatomy/extremity_system.cpp`)**:
   - Geriatric hand & foot sarcopenia 2.0: deep dorsal interosseous gutters, raised extensor
     tendons, 3D tortuous dorsal venous arch relief, asymmetric Heberden (DIP) & Bouchard (PIP)
     osteoarthritic joint nodes, prominent ulnar styloid, hallux valgus & senile onychauxis.
4. **Phase G4 (`src/render/studio_pbr/`, `src/render/procedural_skin_maps.cpp`)**:
   - 3D raised seborrheic keratoses, multi-tone ragged solar lentigines, specular contrast between
     taut cigarette-paper bone-overlying skin and dry matte intertriginous micro-crepe folds, and
     valved nodular varicose/subdermal veins.
5. **Phase G5 (`src/physics/spine_and_contact_solver.cpp`, `tools/native_studio_render/`)**:
   - Adaptive high-density draping (`250K-500K` triangles), full geriatric standing/seated balance
     biomechanics, and closed-loop visual verification.
