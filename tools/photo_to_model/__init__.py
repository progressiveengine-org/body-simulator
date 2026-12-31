# SPDX-License-Identifier: AGPL-3.0-only
"""Photo-to-Model Multi-Backend Character Auto-Modeling Package for Body Simulator.

Unites three complementary estimation paradigms under a strict adult-only (18-95y)
Bayesian schema aligned 1:1 with `src/core/character_fit_profile.h`:
  1. Pure algorithmic / classical computer vision (`backends.algorithmic_cv`)
  2. Pluggable VLM semantic & anthropometric extraction (`backends.vlm_adapter`)
  3. 3D mesh / monocular-reconstruction canonical fitter & C2 Wendland RBF solver
     (`backends.mesh3d_fitter`)
"""

from .schema import (
    AdultAgeInvariantError,
    AppearanceControlsSpec,
    BackendObservation,
    BodyPhenotypeSpec,
    CategoryEstimate,
    CharacterFitConfidence,
    CharacterFitProfile,
    CharacterFitProvenance,
    FacialIdentitySpec,
    MAX_ADULT_AGE_YEARS,
    MIN_ADULT_AGE_YEARS,
    ProfileValidationError,
    RbfControlPointDelta,
    SCHEMA_VERSION,
    ScalarEstimate,
    SnpPanelEstimate,
    SurfaceResidualField,
    infer_snps_from_phenotype,
)
from .fusion import fuse_observations

__all__ = [
    "SCHEMA_VERSION",
    "MIN_ADULT_AGE_YEARS",
    "MAX_ADULT_AGE_YEARS",
    "AdultAgeInvariantError",
    "ProfileValidationError",
    "ScalarEstimate",
    "CategoryEstimate",
    "RbfControlPointDelta",
    "SurfaceResidualField",
    "FacialIdentitySpec",
    "BodyPhenotypeSpec",
    "SnpPanelEstimate",
    "AppearanceControlsSpec",
    "CharacterFitConfidence",
    "CharacterFitProvenance",
    "BackendObservation",
    "CharacterFitProfile",
    "infer_snps_from_phenotype",
    "fuse_observations",
]
