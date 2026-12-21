# Body Simulator

[![License: AGPL-3.0-only](https://img.shields.io/badge/License-AGPL_3.0_only-blue.svg)](LICENSE)
[![C++26](https://img.shields.io/badge/C%2B%2B-26-00599C.svg)](#build-and-test)
[![Engine: Progressive Engine](https://img.shields.io/badge/Engine-Progressive%20Engine-orange.svg)](https://github.com/progressiveengine-org/progressive-engine)

An open-source, physically grounded, parametric 3D human anatomy, biomechanics, and soft-tissue simulator built on top of **[Progressive Engine](https://github.com/progressiveengine-org/progressive-engine)**.

Designed for medical education, anatomical research, space-medicine (microgravity) biomechanics, and future full-scope surgical simulation.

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

## License

Licensed under the **GNU Affero General Public License v3.0 only** (`AGPL-3.0-only`). See [LICENSE](LICENSE).
