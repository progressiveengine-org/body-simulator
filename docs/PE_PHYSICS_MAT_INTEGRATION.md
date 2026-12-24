<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Material Simulator 7.0 (`pe_physics_mat`) Integration for Body Simulator

This strictly additive, zero-breakage header (`include/pe_physics_mat/bodysim_bridge.h`) brings validated biomechanics and multiphysics models from `progressiveengine-org/material-simulator` (7.0, 100/100 V&V 5.0 verified) into `body-simulator`:

- **Incompressible Ogden & Anisotropic HGO Collagen Soft Tissue** (`evaluateOgdenSoftTissue`, `evaluateHgoAnisotropicTissue`)
- **Carter-Hayes Rate-Sensitive Cortical Bone Fracture** (`evaluateCorticalBone`)
- **Carreau-Yasuda Non-Newtonian Whole Blood Rheology** (`evaluateCarreauYasudaBlood`)
- **Pennes Bioheat & Henriques-Moritz Thermal Burn Injury** (`stepBioheatAndBurn`)
- **NIST XCOM Medical X-Ray Attenuation & Hounsfield Units** (`evaluateMedicalXray`)
- **NIJ 0101.06 Behind-Armor Blunt Trauma & Bowen Primary Blast Lung Injury** (`evaluateThoracicTrauma`, `evaluateBlastOverpressureTrauma`)
