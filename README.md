# Body Simulator

[![License: AGPL-3.0-only](https://img.shields.io/badge/License-AGPL_3.0_only-blue.svg)](LICENSE)
[![C++26](https://img.shields.io/badge/C%2B%2B-26-00599C.svg)](#quick-start-native)
[![Engine: Progressive Engine](https://img.shields.io/badge/Engine-Progressive%20Engine-orange.svg)](https://github.com/progressiveengine-org/progressive-engine)
[![Live WebGL2 Demo](https://img.shields.io/badge/Live_Demo-WebGL2_Osteology_Viewer-2ea44f.svg)](https://progressiveengine-org.github.io/body-simulator/)

An open-source, physically grounded, parametric 3D human anatomy, biomechanics, and soft-tissue simulator built on top of **[Progressive Engine](https://github.com/progressiveengine-org/progressive-engine)**.

Designed for medical education, anatomical research, space-medicine (microgravity) biomechanics, `DriveSim.org` articulated driver-rig integration, and future full-scope surgical simulation.

> **Interactive 206-Bone CT Osteology & Kinematics Viewer (WebGL2):** [progressiveengine-org.github.io/body-simulator](https://progressiveengine-org.github.io/body-simulator/)

<p align="center">
  <img src="docs/media/body_simulator_dimorphism_1440p.png" alt="Body Simulator — Native C++26 1440x2560 Studio Render of Parametric Adult Female (left) and Adult Male (right) 206-Bone CT Skeletons" width="480" />
  <br />
  <em>Native C++26 GPU/EGL studio render (1440x2560, 3.0M triangles, 4096px soft PCF shadows, dual-scale SSAO, single-gamma AgX): adult female (23 y, left) and adult male (25 y, right) 206-bone clinical CT statistical shape models with smooth hyaline articular cartilage, oblique pubic symphysis fibrocartilage, flat-ribbon costal arches, 32 permanent teeth with roots, and serrate cranial sutures.</em>
</p>

## Core Principles & Hard Invariants

1. **Adults Only (`18.0` to `95.0` years)**:
   - Body Simulator models **exclusively adult human anatomy** across ages 18 to 95.
   - Child models, pediatric proportions, and tooling to generate them are strictly excluded from every edition (both uncensored and censored) and enforced as compile-time and runtime invariants in `src/core/invariants.h`.
2. **Structural Edition Separation (`FULL` vs `CENSORED`)**:
   - `BS_EDITION=CENSORED`: public build where pelvic/genital anatomical modules are compiled out and non-removable underwear is structurally integrated into the surface geometry.
   - `BS_EDITION=FULL`: full medical/anatomical build (18+ verified access on official hosted deployments).
3. **Procedural, Parametric, Deformable Anatomy (Not Static GLB)**:
   - Every anatomical layer — starting with a morphometrically accurate, parametric skeleton — is synthesized procedurally and calibrated against peer-reviewed morphometry and open datasets, supporting arbitrary poses, interactive soft-tissue deformation, microgravity (`0-G`), dynamic cross-sections, strand-level FOSS hair simulation, and future multiscale (cellular-level) extension.
4. **Universal Engine Stewardship**:
   - Advanced graphics (WebGPU/Compute RHI), continuum physics (`pe_physics`: XPBD, hyperelastic FEM, Cosserat rods, cloth), and hair/SSS modules are designed as reusable extensions to Progressive Engine without breaking or removing functionality for DriveSim or other projects.
5. **Strict English-Only Repository Policy**:
   - All source code, comments, documentation, filenames, commit titles, commit bodies, issues, and pull requests must be in English (validated automatically by CI and local git hooks using a positive Latin-alphabet allowlist, allowing standard Latin diacritics in proper names and bibliographic citations).
   - Localized UI strings and translated user tutorials live exclusively under `l10n/`.

## Project Layout

- `external/progressive-engine/` — Progressive Engine git submodule (`C++26`, native SDL3/GLES3 + WebAssembly/WebGL2)
- `docs/` — System architecture, milestone roadmap, literature taxonomy, and subagent orchestration guide
- `src/` — Core anatomical invariants, procedural skeleton synthesis, biomechanics, pathology engine, and application runtime
- `tests/` — Unit tests enforcing anatomical invariants, age bounds, edition separation, and physics accuracy
- `tools/` — English-only CI validator, git hooks, literature harvesting orchestration, and Google Drive vault sync manifests
- `research/` — Machine-readable taxonomy, lightweight open-access catalogs, paywall wishlist registry, and verified extracted parameter tables (raw PDFs/XMLs/datasets are stored externally in the 30 TB Google Drive research vault)
- `l10n/` — Isolated directory for UI and tutorial localizations

## Quick Start (Native)

```bash
git clone --recursive https://github.com/progressiveengine-org/body-simulator.git
cd body-simulator
./tools/install_hooks.sh

# Build censored public edition (default) or full medical edition:
cmake -B build -G Ninja -DBS_EDITION=CENSORED -DBS_TESTS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Documentation

- [System Architecture](docs/ARCHITECTURE.md)
- [Milestone Roadmap](docs/ROADMAP.md)
- [Literature Taxonomy & Vault Policy](docs/LITERATURE_TAXONOMY.md)
- [KoiCompute Subagent & Workflow Guide](docs/KOICOMPUTE_SUBAGENT_GUIDE.md)

## Disclaimer

All human bodies generated by Body Simulator are purely procedural, statistical, and anatomical simulations synthesized from anonymized population morphometrics, biomechanics, and medical literature. **Any resemblance to real persons, living or deceased, is purely coincidental.**

Body Simulator is strictly limited to adult human anatomy (ages 18-95) and is intended for educational, scientific, ergonomic, and medical research purposes; it is not a certified clinical diagnostic device.

## License

Licensed under the **GNU Affero General Public License v3.0 only** (`AGPL-3.0-only`). See [LICENSE](LICENSE).
