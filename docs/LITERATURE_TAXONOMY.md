# Literature Taxonomy & 30 TB Vault Policy

## 13 Core Research Domains

| ID | Key | Scope | Format Priority |
|---|---|---|---|
| `D01` | `osteology_skeleton` | Bone anatomy, osteology, pelvic/foramen morphometry, vertebral/dental/cranial metrics, aging bone changes, ANSUR/CT reference data | JATS XML, Data tables, PDF |
| `D02` | `anthropometry_populations` | Adult 18-95 anthropometry by sex and population (incl. Finnish, Estonian, Irish, Norwegian, global), skin pigmentation, hair traits, dimorphism | Tables, CSV/Datasets, JATS XML |
| `D03` | `biomechanics_soft_tissue` | Skin/fat/muscle/ligament/cartilage constitutive models (Ogden, Neo-Hookean, viscoelasticity), indentation, jiggle, organ prolapse | Equations, JATS XML, arXiv PDF |
| `D04` | `pathology_adult_epidemiology` | All adult diseases (ICD-11), anatomical variants, rare conditions, age/sex prevalence priors | JATS XML, PMC OA, Bookshelf |
| `D05` | `physiology_reproductive` | Menstrual cycle, pregnancy, labor/obstetric mechanics, common cold/fever, tissue healing | JATS XML, PMC OA, Bookshelf |
| `D06` | `space_medicine_zero_g` | Zero-gravity / microgravity human biomechanics, tissue fluid shifts, anatomical adaptation | NASA/ESA OA, arXiv, JATS XML |
| `D07` | `graphics_soft_fem_xpbd` | XPBD, hyperelastic FEM, MPM, MLS-MPM, real-time soft-tissue deformation, cutting, articulated musculoskeletal sim | arXiv, ACM/Eurographics OA, PDF |
| `D08` | `graphics_sss_skin_volumetric` | Biological skin rendering, multi-layer subsurface scattering, OIT, deep opacity, volumetric cross-sections | arXiv, PDF, JATS XML |
| `D09` | `graphics_foss_hair` | Hair strand simulation (Cosserat rods/super-helices), interpolation, Marschner/Chiang shading, eyelashes, HairWorks comparison | arXiv, PDF, patents |
| `D10` | `procedural_geometry_patents` | SDF/implicit surfaces, procedural anatomy meshes, medical visualization, FOSS graphics patents & clearance | Patents, arXiv, PDF |
| `D11` | `motion_musculoskeletal_thermoregulation` | Hill-type muscle activation, joint torques (OpenSim/Rajagopal), dynamic actions & crowds, Fiala/Stolwijk thermoregulation, regional eccrine sweating, dermal flushing, GPU crowd LOD | JATS XML, OpenSim models, arXiv PDF |
| `D12` | `tissue_damage_fatigue_ergonomics_forensics` | Universal tissue strength/fracture/mucus rheology, cyclic intervertebral disc & cartilage fatigue wear, NIOSH/optimal ergonomic motion synthesis, chemical/oxidative (`KMnO4`, caustic) & Arrhenius thermal burns, severe trauma & forensic biomechanics | JATS XML, PMC OA, arXiv PDF |
| `D13` | `biological_fluids_hemodynamics_rheology` | External & internal human fluids: non-Newtonian blood (Carreau-Yasuda/Casson, coagulation, hemorrhage), CSF, synovial, interstitial/lymphatic Starling flow, tears/saliva/sweat thin-film & GPU SPH/PBF/MPM fluid rendering | JATS XML, arXiv PDF |

## Open-Access vs Paywall Handling Policy

1. **Open Access First**:
   - Prefer **JATS XML** from PMC Open Access Subset / Europe PMC over raster PDFs (cleaner text, structured sections/tables, no images needed for weak LLM subagents).
   - Prefer open textbooks and chapters from NCBI Bookshelf (enforces human review and enables `StatPearls` wide coverage).
   - Prefer arXiv HTML/source/PDF for graphics/physics/robotics papers.
   - Always record exact license (`CC BY`, `CC0`, `PMC OA`, `arXiv`, `Public Domain`, etc.) in metadata.
2. **No Shadow Libraries**:
   - Only sanctioned open-access APIs/repositories and publisher-provided OA copies. Never scrape or use shadow libraries.
3. **Paywall Wishlist**:
   - Every closed-access paper encountered in searches is automatically recorded in `research/paywall_wishlist.jsonl` and `research/paywall_wishlist.csv` with:
     - identifiers (`doi`, `pmid`, `openalex_id`, `isbn`, `arxiv_id`),
     - title, authors, publication year, journal/venue, publisher,
     - citation count, OA status, OA URL if any,
     - full official abstract (when available),
     - assigned domain, priority (`P0` critical -> `P3` background),
     - `status` (`open_wishlist`, `found_preprint`, `purchased`, `licensed`, `skipped`).
   - The user reviews this wishlist and decides on searching for alternate authorized access or purchasing individually.
4. **Storage Separation**:
   - Raw files (PDF, JATS XML, textbooks, CT/MRI scans) live in Google Drive (30 TB vault).
   - Git stores only scripts, manifests, catalogs, and extracted numeric parameter tables with provenance citations.
