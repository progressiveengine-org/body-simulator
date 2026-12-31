# SPDX-License-Identifier: AGPL-3.0-only
"""Strict schema, adult-only invariants (18-95y), and C++ engine mappers for photo-to-model.

Aligns 1:1 with:
  - `src/core/invariants.h` (strict adult bounds 18.0-95.0 years)
  - `src/core/body_params.h` (`BodyGenome`, `BodyPhenotypeParams`, `AncestryCluster`,
    `IrisColorPreset`, `HairCurlClass`)
  - `src/core/human_genotype.h` (`HumanGenotype`, `HumanSnpPanel`, `CutaneousHistorySpec`)
  - `src/core/character_fit_profile.h` (`CharacterFitProfile`, `AppearanceControlsSpec`,
    `FacialIdentityEstimate`, `SurfaceResidualField`)
  - `src/anatomy/hair/hair_presets_and_audit.cpp` (`parse_hairstyle_preset` slugs)
  - `tools/native_studio_render/studio_render/studio_render_cli.cpp` (`bs_studio_render` flags)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCHEMA_VERSION = 1
PIPELINE_VERSION = "0.1.0"

# Hard adult-only bounds matching `src/core/invariants.h`
MIN_ADULT_AGE_YEARS = 18.0
MAX_ADULT_AGE_YEARS = 95.0
MIN_ADULT_HEIGHT_M = 1.30
MAX_ADULT_HEIGHT_M = 2.35

MAX_HEAD_RBF_ANCHORS = 256
MAX_BODY_RBF_ANCHORS = 512

BIOLOGICAL_SEX_VALUES = ("male", "female")

ANCESTRY_CLUSTERS = (
    "NorthernNortheasternEuropean",
    "CentralWesternEuropean",
    "SouthernMediterranean",
    "EasternEuropean",
    "SubSaharanAfrican",
    "NorthAfricanMiddleEastern",
    "EastAsian",
    "SouthAsian",
    "SoutheastAsian",
    "IndigenousAmericas",
    "IndigenousOceania",
    "IndigenousCircumpolar",
    "CustomAdmixed",
)

IRIS_COLOR_PRESETS = (
    "Blue",
    "GreyBlue",
    "Green",
    "Hazel",
    "Amber",
    "LightBrown",
    "DarkBrown",
    "CustomHeterochromia",
)

HAIR_CURL_CLASSES = (
    "Type1A", "Type1B", "Type1C",
    "Type2A", "Type2B", "Type2C",
    "Type3A", "Type3B", "Type3C",
    "Type4A", "Type4B", "Type4C",
)

# Canonical hairstyle slugs accepted by `bs::anatomy::parse_hairstyle_preset`.
HAIRSTYLE_SLUGS = (
    "auto",
    "shoulder_waves",
    "side_sweep",
    "short_crop",
    "short_wavy",
    "messy_curly",
    "low_bun",
    "buzzed_sides",
    "high_ponytail",
    "trimmed_silver",
    "floppy",
    "close_crop",
    "windswept",
    "brushed_back",
    "high_bun",
    "bald",
    "side_braid",
    "short_receding",
    "fade_crop",
    "parted_swept",
    "bob",
    "rugged_tousled",
    "headscarf_bun",
    "swept_shoulder",
    "surgeon_ponytail",
    "receding_fringe",
    "edwardian_updo",
    "regency_waves",
    "wavy_espresso",
)

BODY_HAIR_STYLES = (
    "natural_adult",
    "trimmed",
    "sparse",
    "shaved_smooth",
)

BODY_HAIR_TO_CPP = {
    "natural_adult": "BodyHairStylePreset::NaturalAdult",
    "trimmed": "BodyHairStylePreset::Trimmed",
    "sparse": "BodyHairStylePreset::Sparse",
    "shaved_smooth": "BodyHairStylePreset::ShavedSmooth",
}

REGION_KIND_VALUES = ("head_face", "trunk", "upper_limb", "lower_limb")

REGION_KIND_TO_CPP = {
    "head_face": "ResidualRegionKind::HeadFace",
    "trunk": "ResidualRegionKind::Trunk",
    "upper_limb": "ResidualRegionKind::UpperLimb",
    "lower_limb": "ResidualRegionKind::LowerLimb",
}

FACIAL_IDENTITY_AXES = (
    "face_width",
    "face_length",
    "jaw_width",
    "jaw_angle",
    "chin_projection",
    "cheekbone_height",
    "cheekbone_width",
    "brow_ridge",
    "eye_size",
    "eye_tilt",
    "eye_depth",
    "epicanthus_fold",
    "nose_bridge_height",
    "nose_width",
    "nose_length",
    "nose_tip_tilt",
    "upper_lip_fullness",
    "lower_lip_fullness",
    "mouth_width",
    "ear_projection",
)


class ProfileValidationError(ValueError):
    """Raised when a CharacterFitProfile or backend payload fails invariant checks."""


class AdultAgeInvariantError(ProfileValidationError):
    """Raised whenever a minor or out-of-range age (<18.0 or >95.0) is encountered."""


def _is_finite(val: float) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def check_adult_age(age_years: float, context: str = "age_years") -> float:
    """Strictly validates that `age_years` is finite and within [18.0, 95.0].

    Never silently clamps minors (<18.0) to 18.0: rejects immediately with
    `AdultAgeInvariantError`.
    """
    if not _is_finite(age_years):
        raise AdultAgeInvariantError(f"Rejected: {context} must be a finite number.")
    age = float(age_years)
    if age < MIN_ADULT_AGE_YEARS or age > MAX_ADULT_AGE_YEARS:
        raise AdultAgeInvariantError(
            f"Rejected: {context}={age:.2f} violates strict adult-only bounds "
            f"[{MIN_ADULT_AGE_YEARS:.1f}, {MAX_ADULT_AGE_YEARS:.1f}] years."
        )
    return age


def ita_deg_to_fitzpatrick(ita_deg: float) -> int:
    """Del Bino & Bernerd (2013) ITA deg -> Fitzpatrick I-VI (matching human_genotype.cpp)."""
    if ita_deg > 55.0:
        return 1
    if ita_deg > 41.0:
        return 2
    if ita_deg > 28.0:
        return 3
    if ita_deg > 10.0:
        return 4
    if ita_deg > -30.0:
        return 5
    return 6


def ita_deg_to_eumelanin(ita_deg: float, uv_tan_01: float = 0.12) -> float:
    """Inverse of `human_genotype.cpp` ITA formula (`ita = 66 - 116 * mel_norm^0.86 - 4 * tan`)."""
    raw = (66.0 - 4.0 * clamp(uv_tan_01, 0.0, 1.0) - float(ita_deg)) / 116.0
    mel_norm = clamp(raw, 0.0, 1.0) ** (1.0 / 0.86)
    return clamp(0.015 + 0.415 * mel_norm, 0.018, 0.435)


def eumelanin_to_ita_deg(eumelanin_01: float, uv_tan_01: float = 0.12) -> float:
    """Forward Del Bino ITA model matching `src/core/human_genotype.cpp` line 134."""
    mel_norm = clamp((float(eumelanin_01) - 0.015) / 0.415, 0.0, 1.0)
    return clamp(66.0 - 116.0 * (mel_norm ** 0.86) - 4.0 * clamp(uv_tan_01, 0.0, 1.0), -54.0, 67.0)


@dataclass
class ScalarEstimate:
    """One scalar measurement with confidence in [0, 1] and optional uncertainty sigma."""

    value: float
    confidence: float
    source: str
    sigma: Optional[float] = None

    def validate(self, name: str = "scalar") -> None:
        if not _is_finite(self.value):
            raise ProfileValidationError(f"{name}.value must be finite")
        if not _is_finite(self.confidence) or not (0.0 <= self.confidence <= 1.0):
            raise ProfileValidationError(f"{name}.confidence must lie in [0.0, 1.0]")
        if self.sigma is not None and (not _is_finite(self.sigma) or self.sigma <= 0.0):
            raise ProfileValidationError(f"{name}.sigma must be positive finite when set")


@dataclass
class CategoryEstimate:
    """One categorical estimate with confidence and optional probability distribution."""

    value: str
    confidence: float
    source: str
    distribution: Dict[str, float] = field(default_factory=dict)

    def validate(self, allowed: Tuple[str, ...], name: str = "category") -> None:
        if self.value not in allowed:
            raise ProfileValidationError(
                f"{name}.value={self.value!r} not in allowed set {allowed}"
            )
        if not _is_finite(self.confidence) or not (0.0 <= self.confidence <= 1.0):
            raise ProfileValidationError(f"{name}.confidence must lie in [0.0, 1.0]")


@dataclass
class RbfControlPointDelta:
    """Compact C2 Wendland RBF control-point delta matching C++ `bs::RbfControlPointDelta`."""

    cx: float = 0.0
    cy: float = 0.0
    cz: float = 0.0
    ca: float = 0.0
    wx: float = 0.0
    wy: float = 0.0
    wz: float = 0.0
    support_radius_m: float = 0.065
    region: str = "head_face"

    def validate(self) -> None:
        vals = (self.cx, self.cy, self.cz, self.ca, self.wx, self.wy, self.wz, self.support_radius_m)
        if not all(_is_finite(v) for v in vals):
            raise ProfileValidationError("RbfControlPointDelta contains non-finite value")
        if not (0.005 <= self.support_radius_m <= 1.0):
            raise ProfileValidationError(
                f"support_radius_m={self.support_radius_m} outside [0.005, 1.0] m"
            )
        if self.region not in REGION_KIND_VALUES:
            raise ProfileValidationError(f"Unknown RBF region={self.region!r}")


@dataclass
class SurfaceResidualField:
    """Portable sparse C2 Wendland RBF displacement field matching C++ `bs::SurfaceResidualField`."""

    enabled: bool = False
    bilateral_symmetric: bool = True
    default_support_radius_m: float = 0.065
    max_displacement_mm: float = 25.0
    rms_fit_error_mm: float = 0.0
    anchors: List[RbfControlPointDelta] = field(default_factory=list)

    def validate(self, max_anchors: int) -> None:
        if len(self.anchors) > max_anchors:
            raise ProfileValidationError(
                f"SurfaceResidualField has {len(self.anchors)} anchors > max {max_anchors}"
            )
        if not _is_finite(self.default_support_radius_m) or self.default_support_radius_m < 0.005:
            raise ProfileValidationError("default_support_radius_m must be >= 0.005 m")
        if not _is_finite(self.max_displacement_mm) or not (0.0 <= self.max_displacement_mm <= 120.0):
            raise ProfileValidationError("max_displacement_mm must lie in [0.0, 120.0] mm")
        if not _is_finite(self.rms_fit_error_mm) or self.rms_fit_error_mm < 0.0:
            raise ProfileValidationError("rms_fit_error_mm must be >= 0.0")
        for anchor in self.anchors:
            anchor.validate()

    def evaluate_wendland_c2(
        self,
        points_m: np.ndarray,
        air_gap_a: Optional[np.ndarray] = None,
        depth_attenuation: float = 1.0,
    ) -> np.ndarray:
        """Vectorized evaluation matching C++ `SurfaceResidualField::evaluate_c2_delta`."""
        pts = np.asarray(points_m, dtype=np.float64)
        if pts.ndim == 1:
            pts = pts[None, :]
            single = True
        else:
            single = False
        out = np.zeros_like(pts, dtype=np.float64)
        if not self.enabled or not self.anchors or depth_attenuation <= 1e-5:
            return out[0] if single else out

        n_pts = pts.shape[0]
        a_coord = np.zeros(n_pts, dtype=np.float64) if air_gap_a is None else np.asarray(air_gap_a, dtype=np.float64).reshape(-1)
        px = np.abs(pts[:, 0]) if self.bilateral_symmetric else pts[:, 0]
        sgn_x = np.where((pts[:, 0] < 0.0) & self.bilateral_symmetric, -1.0, 1.0)
        py = pts[:, 1]
        pz = pts[:, 2]

        dx = np.zeros(n_pts, dtype=np.float64)
        dy = np.zeros(n_pts, dtype=np.float64)
        dz = np.zeros(n_pts, dtype=np.float64)

        for anc in self.anchors:
            r_sup = anc.support_radius_m if anc.support_radius_m > 1e-4 else self.default_support_radius_m
            inv_r = 1.0 / max(1e-4, r_sup)
            d0 = px - anc.cx
            d1 = py - anc.cy
            d2 = pz - anc.cz
            d3 = a_coord - anc.ca
            r = np.sqrt(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3)
            q = r * inv_r
            mask = q < 1.0
            if np.any(mask):
                u = 1.0 - q[mask]
                w = (u * u) ** 2 * (4.0 * q[mask] + 1.0)
                dx[mask] += w * anc.wx
                dy[mask] += w * anc.wy
                dz[mask] += w * anc.wz

            if self.bilateral_symmetric and anc.cx > 1e-4:
                dm0 = px + anc.cx
                rm = np.sqrt(dm0 * dm0 + d1 * d1 + d2 * d2 + d3 * d3)
                qm = rm * inv_r
                mm = qm < 1.0
                if np.any(mm):
                    um = 1.0 - qm[mm]
                    wm = (um * um) ** 2 * (4.0 * qm[mm] + 1.0)
                    dx[mm] -= wm * anc.wx
                    dy[mm] += wm * anc.wy
                    dz[mm] += wm * anc.wz

        out[:, 0] = dx * sgn_x * depth_attenuation
        out[:, 1] = dy * depth_attenuation
        out[:, 2] = dz * depth_attenuation

        cap_m = max(0.0, self.max_displacement_mm) * 0.001 * depth_attenuation
        if cap_m > 1e-6:
            mag = np.linalg.norm(out, axis=1)
            over = mag > cap_m
            if np.any(over):
                out[over] *= (cap_m / mag[over])[:, None]
        return out[0] if single else out


@dataclass
class FacialIdentitySpec:
    """20 orthogonal craniofacial identity axes mirroring `bs::anatomy::FacialIdentityParams`."""

    face_width: float = 0.0
    face_length: float = 0.0
    jaw_width: float = 0.0
    jaw_angle: float = 0.0
    chin_projection: float = 0.0
    cheekbone_height: float = 0.0
    cheekbone_width: float = 0.0
    brow_ridge: float = 0.0
    eye_size: float = 0.0
    eye_tilt: float = 0.0
    eye_depth: float = 0.0
    epicanthus_fold: float = 0.0
    nose_bridge_height: float = 0.0
    nose_width: float = 0.0
    nose_length: float = 0.0
    nose_tip_tilt: float = 0.0
    upper_lip_fullness: float = 0.0
    lower_lip_fullness: float = 0.0
    mouth_width: float = 0.0
    ear_projection: float = 0.0

    def validate(self) -> None:
        for axis in FACIAL_IDENTITY_AXES:
            val = getattr(self, axis)
            if not _is_finite(val):
                raise ProfileValidationError(f"facial_identity.{axis} must be finite")
            lo = 0.0 if axis == "epicanthus_fold" else -1.0
            if not (lo <= val <= 1.0):
                raise ProfileValidationError(
                    f"facial_identity.{axis}={val} outside [{lo}, 1.0]"
                )


@dataclass
class BodyPhenotypeSpec:
    """Whole-body soft-tissue somatotype controls mirroring `bs::BodyPhenotypeParams`."""

    gynoid_android_bias: float = 0.0
    waist_taper_bias: float = 0.0
    gluteal_projection_scale: float = 1.0
    thigh_fullness_scale: float = 1.0
    breast_volume_scale: float = 1.0
    breast_ptosis_bias: float = 0.0
    breast_upper_pole_bias: float = 0.0

    def validate(self) -> None:
        bounds = {
            "gynoid_android_bias": (-1.0, 1.0),
            "waist_taper_bias": (-1.0, 1.0),
            "gluteal_projection_scale": (0.65, 1.55),
            "thigh_fullness_scale": (0.75, 1.35),
            "breast_volume_scale": (0.45, 2.00),
            "breast_ptosis_bias": (-0.50, 1.50),
            "breast_upper_pole_bias": (-1.0, 1.0),
        }
        for key, (lo, hi) in bounds.items():
            v = getattr(self, key)
            if not _is_finite(v) or not (lo <= v <= hi):
                raise ProfileValidationError(f"phenotype.{key}={v} outside [{lo}, {hi}]")


@dataclass
class SnpPanelEstimate:
    """Core HIrisPlex-S pigmentation, follicular, and structural SNP dosages (0, 1, or 2)."""

    rs12913832_herc2_g: int = 2
    rs1426654_slc24a5_a: int = 2
    rs16891982_slc45a2_g: int = 2
    rs1805007_mc1r_t: int = 0
    rs1805008_mc1r_t: int = 0
    rs12203592_irf4_t: int = 1
    rs12821256_kitlg_c: int = 1
    rs1042602_tyr_a: int = 1
    rs1800407_oca2_t: int = 0
    rs12896399_slc24a4_t: int = 1
    rs3827760_edar_g: int = 0
    rs11803731_tchh_t: int = 0
    rs17646946_prss53_a: int = 0
    rs4864809_pax3_a: int = 1
    rs1815739_actn3_c: int = 1
    rs9939609_fto_a: int = 0
    rs1229984_adh1b_t: int = 0

    def validate(self) -> None:
        for k, v in asdict(self).items():
            if not isinstance(v, int) or isinstance(v, bool) or v < 0 or v > 2:
                raise ProfileValidationError(f"estimated_snps.{k}={v!r} must be integer 0, 1, or 2")


@dataclass
class AppearanceControlsSpec:
    """Unified appearance controls mirroring C++ `bs::AppearanceControlsSpec`."""

    hairstyle_slug: str = "auto"
    hair_curl: str = "Type1B"
    hair_eumelanin_01: float = 0.28
    hair_pheomelanin_01: float = 0.14
    hair_graying_01: float = 0.0
    hair_root_rgb_srgb: List[float] = field(default_factory=lambda: [0.38, 0.29, 0.18])
    hair_tip_rgb_srgb: List[float] = field(default_factory=lambda: [0.46, 0.36, 0.23])
    hair_root_to_tip_lightness_delta: float = 0.0
    eyebrow_density_01: float = 0.65
    beard_grooming_01: float = 0.0
    body_hair_style: str = "natural_adult"

    iris_color: str = "Blue"
    iris_stromal_melanin_01: float = 0.06
    iris_rgb_srgb: List[float] = field(default_factory=lambda: [0.34, 0.45, 0.56])

    skin_ita_deg: float = 52.0
    fitzpatrick_type: int = 2
    skin_eumelanin_01: float = 0.055
    skin_pheomelanin_01: float = 0.045
    freckle_expression_01: float = 0.15
    uv_tan_01: float = 0.12
    eyebrow_scar_01: float = 0.0
    cheek_burn_scar_01: float = 0.0

    ear_flare_deg: float = 24.0
    nasal_hump: float = 0.0
    nasal_width: float = 0.0
    nasal_tip_rot_deg: float = 0.0

    def validate(self) -> None:
        if self.hairstyle_slug not in HAIRSTYLE_SLUGS:
            raise ProfileValidationError(f"Unknown hairstyle_slug={self.hairstyle_slug!r}")
        if self.hair_curl not in HAIR_CURL_CLASSES:
            raise ProfileValidationError(f"Unknown hair_curl={self.hair_curl!r}")
        if self.body_hair_style not in BODY_HAIR_STYLES:
            raise ProfileValidationError(f"Unknown body_hair_style={self.body_hair_style!r}")
        if self.iris_color not in IRIS_COLOR_PRESETS:
            raise ProfileValidationError(f"Unknown iris_color={self.iris_color!r}")
        if not isinstance(self.fitzpatrick_type, int) or not (1 <= self.fitzpatrick_type <= 6):
            raise ProfileValidationError(f"fitzpatrick_type={self.fitzpatrick_type} outside 1..6")
        bounds = {
            "hair_eumelanin_01": (0.01, 1.0),
            "hair_pheomelanin_01": (0.0, 1.0),
            "hair_graying_01": (0.0, 1.0),
            "hair_root_to_tip_lightness_delta": (-35.0, 35.0),
            "eyebrow_density_01": (0.0, 1.0),
            "beard_grooming_01": (0.0, 1.0),
            "iris_stromal_melanin_01": (0.01, 1.0),
            "skin_ita_deg": (-60.0, 72.0),
            "skin_eumelanin_01": (0.005, 0.50),
            "skin_pheomelanin_01": (0.0, 0.30),
            "freckle_expression_01": (0.0, 1.0),
            "uv_tan_01": (0.0, 1.0),
            "eyebrow_scar_01": (0.0, 1.0),
            "cheek_burn_scar_01": (0.0, 1.0),
            "ear_flare_deg": (12.0, 46.0),
            "nasal_hump": (-1.0, 1.0),
            "nasal_width": (-1.0, 1.0),
            "nasal_tip_rot_deg": (-18.0, 18.0),
        }
        for key, (lo, hi) in bounds.items():
            v = getattr(self, key)
            if not _is_finite(v) or not (lo <= v <= hi):
                raise ProfileValidationError(f"appearance.{key}={v} outside [{lo}, {hi}]")
        for rgb_name in ("hair_root_rgb_srgb", "hair_tip_rgb_srgb", "iris_rgb_srgb"):
            rgb = getattr(self, rgb_name)
            if not isinstance(rgb, list) or len(rgb) != 3 or not all(_is_finite(c) and 0.0 <= c <= 1.0 for c in rgb):
                raise ProfileValidationError(f"appearance.{rgb_name} must be 3 floats in [0.0, 1.0]")


@dataclass
class CharacterFitConfidence:
    """Per-domain posterior confidence vector in [0.0, 1.0]."""

    demographics: float = 0.0
    skin_chromophores: float = 0.0
    iris_appearance: float = 0.0
    hair_appearance: float = 0.0
    craniofacial_geometry: float = 0.0
    body_anthropometry: float = 0.0
    head_surface_rbf: float = 0.0
    body_surface_rbf: float = 0.0
    overall: float = 0.0

    def validate(self) -> None:
        for k, v in asdict(self).items():
            if not _is_finite(v) or not (0.0 <= v <= 1.0):
                raise ProfileValidationError(f"confidence.{k}={v} outside [0.0, 1.0]")


@dataclass
class CharacterFitProvenance:
    """Provenance and privacy-safe audit record for a CharacterFitProfile."""

    active_backends: List[str] = field(default_factory=list)
    pipeline_version: str = PIPELINE_VERSION
    cv_backend_tag: str = ""
    vlm_provider_tag: str = ""
    mesh3d_generator_tag: str = ""
    face_image_sha256: str = ""
    body_image_sha256: str = ""
    head_mesh_sha256: str = ""
    body_mesh_sha256: str = ""
    adult_age_verified: bool = False
    fusion_conflict_count: int = 0


@dataclass
class BackendObservation:
    """Standardized output contract emitted by each backend prior to Bayesian fusion."""

    backend_name: str
    backend_version: str = PIPELINE_VERSION
    scalars: Dict[str, ScalarEstimate] = field(default_factory=dict)
    categories: Dict[str, CategoryEstimate] = field(default_factory=dict)
    vectors: Dict[str, Tuple[List[float], float]] = field(default_factory=dict)
    head_surface_rbf: Optional[SurfaceResidualField] = None
    body_surface_rbf: Optional[SurfaceResidualField] = None
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    adult_age_flag: Optional[bool] = None
    source_hashes: Dict[str, str] = field(default_factory=dict)
    provider_tag: str = ""


def infer_snps_from_phenotype(
    *,
    skin_eumelanin_01: float,
    skin_pheomelanin_01: float,
    iris_color: str,
    hair_eumelanin_01: float,
    hair_pheomelanin_01: float,
    hair_curl: str,
    freckle_expression_01: float,
    ancestry: str,
    nose_bridge_height: float = 0.0,
    smmi: float = 7.8,
    body_fat_fraction: float = 0.21,
    sex: str = "female",
) -> SnpPanelEstimate:
    """Inverse HIrisPlex-S & follicular allele estimator calibrated to `human_genotype.cpp`.

    Maps fused optical chromophores and morphological cues into plausible diploid SNP
    dosages (0, 1, or 2) so `evaluate_human_genotype()` reproduces consistent skin,
    iris, hair, freckle, and curl phenotypes.
    """
    snps = SnpPanelEstimate()

    # 1. Iris HERC2/OCA2 (rs12913832) & OCA2 R419Q (rs1800407)
    if iris_color in ("Blue", "GreyBlue"):
        snps.rs12913832_herc2_g = 2
        snps.rs1800407_oca2_t = 0
    elif iris_color == "Green":
        snps.rs12913832_herc2_g = 1
        snps.rs1800407_oca2_t = 2
    elif iris_color in ("Hazel", "Amber"):
        snps.rs12913832_herc2_g = 1
        snps.rs1800407_oca2_t = 1
    elif iris_color == "LightBrown":
        snps.rs12913832_herc2_g = 1
        snps.rs1800407_oca2_t = 0
    else:
        snps.rs12913832_herc2_g = 0
        snps.rs1800407_oca2_t = 0

    # 2. Core skin pigmentation loci (SLC24A5, SLC45A2, TYR)
    if skin_eumelanin_01 <= 0.095:
        snps.rs1426654_slc24a5_a = 2
        snps.rs16891982_slc45a2_g = 2
        snps.rs1042602_tyr_a = 2 if skin_eumelanin_01 < 0.045 else 1
    elif skin_eumelanin_01 <= 0.165:
        snps.rs1426654_slc24a5_a = 2
        snps.rs16891982_slc45a2_g = 1
        snps.rs1042602_tyr_a = 1
    elif skin_eumelanin_01 <= 0.255:
        snps.rs1426654_slc24a5_a = 1
        snps.rs16891982_slc45a2_g = 1 if ancestry in ("SouthernMediterranean", "NorthAfricanMiddleEastern", "EastAsian") else 0
        snps.rs1042602_tyr_a = 0
    elif skin_eumelanin_01 <= 0.345:
        snps.rs1426654_slc24a5_a = 1
        snps.rs16891982_slc45a2_g = 0
        snps.rs1042602_tyr_a = 0
    else:
        snps.rs1426654_slc24a5_a = 0
        snps.rs16891982_slc45a2_g = 0
        snps.rs1042602_tyr_a = 0

    if ancestry in ("EastAsian", "SoutheastAsian", "IndigenousAmericas"):
        snps.rs1426654_slc24a5_a = 0 if skin_eumelanin_01 > 0.11 else 1
        snps.rs16891982_slc45a2_g = 0

    # 3. MC1R & IRF4 (pheomelanin / red hair / freckling)
    if hair_pheomelanin_01 >= 0.52 and hair_eumelanin_01 < 0.40:
        snps.rs1805007_mc1r_t = 1
        snps.rs1805008_mc1r_t = 1
    elif skin_pheomelanin_01 >= 0.085 or freckle_expression_01 >= 0.55:
        snps.rs1805007_mc1r_t = 1
        snps.rs1805008_mc1r_t = 0
    else:
        snps.rs1805007_mc1r_t = 0
        snps.rs1805008_mc1r_t = 0

    snps.rs12203592_irf4_t = 2 if freckle_expression_01 > 0.65 else (1 if freckle_expression_01 > 0.22 or iris_color == "Blue" else 0)

    # 4. KITLG & SLC24A4 (blonde/light hair enhancer)
    if hair_eumelanin_01 < 0.26:
        snps.rs12821256_kitlg_c = 2
        snps.rs12896399_slc24a4_t = 2
    elif hair_eumelanin_01 < 0.48:
        snps.rs12821256_kitlg_c = 1
        snps.rs12896399_slc24a4_t = 1
    else:
        snps.rs12821256_kitlg_c = 0
        snps.rs12896399_slc24a4_t = 0

    # 5. Follicular EDAR / TCHH / PRSS53
    if ancestry in ("EastAsian", "SoutheastAsian", "IndigenousAmericas", "IndigenousCircumpolar") and hair_curl in ("Type1A", "Type1B"):
        snps.rs3827760_edar_g = 2 if hair_curl == "Type1A" else 1
        snps.rs11803731_tchh_t = 0
        snps.rs17646946_prss53_a = 0
    else:
        snps.rs3827760_edar_g = 0
        curl_idx = HAIR_CURL_CLASSES.index(hair_curl) if hair_curl in HAIR_CURL_CLASSES else 1
        if curl_idx <= 1:
            snps.rs11803731_tchh_t, snps.rs17646946_prss53_a = 0, 0
        elif curl_idx == 2:
            snps.rs11803731_tchh_t, snps.rs17646946_prss53_a = 0, 1
        elif curl_idx == 3:
            snps.rs11803731_tchh_t, snps.rs17646946_prss53_a = 1, 0
        elif curl_idx == 4:
            snps.rs11803731_tchh_t, snps.rs17646946_prss53_a = 1, 1
        elif curl_idx == 5:
            snps.rs11803731_tchh_t, snps.rs17646946_prss53_a = 2, 0
        else:
            snps.rs11803731_tchh_t, snps.rs17646946_prss53_a = 2, 1

    # 6. Craniofacial PAX3 & Musculoskeletal ACTN3 / FTO
    snps.rs4864809_pax3_a = 2 if nose_bridge_height > 0.28 else (0 if nose_bridge_height < -0.28 else 1)
    smmi_ref = 9.2 if sex == "male" else 7.2
    bf_ref = 0.17 if sex == "male" else 0.23
    snps.rs1815739_actn3_c = 2 if smmi > smmi_ref + 0.8 else (0 if smmi < smmi_ref - 0.8 else 1)
    snps.rs9939609_fto_a = 2 if body_fat_fraction > bf_ref + 0.08 else (1 if body_fat_fraction > bf_ref + 0.03 else 0)
    snps.rs1229984_adh1b_t = 1 if ancestry in ("EastAsian", "SoutheastAsian") else 0
    return snps


def sanitize_cpp_identifier(raw: str) -> str:
    """Converts a profile slug into a safe ASCII snake_case C++ identifier."""
    s = re.sub(r"[^A-Za-z0-9]+", "_", raw.strip()).strip("_").lower()
    if not s:
        s = "fitted_adult"
    if s[0].isdigit():
        s = "p_" + s
    return s


@dataclass
class CharacterFitProfile:
    """Top-level unified profile matching `bs::CharacterFitProfile` in C++26."""

    schema_version: int = SCHEMA_VERSION
    profile_id: str = "fitted_adult_01"
    display_label: str = "Fitted Adult Profile"

    age_years: float = 23.0
    height_m: float = 1.74
    sex: str = "female"
    ancestry: str = "NorthernNortheasternEuropean"
    skeletal_frame_scale: float = 1.0
    body_fat_fraction: float = 0.20
    skeletal_muscle_mass_index: float = 7.8

    phenotype: BodyPhenotypeSpec = field(default_factory=BodyPhenotypeSpec)
    estimated_snps: SnpPanelEstimate = field(default_factory=SnpPanelEstimate)
    facial_identity: FacialIdentitySpec = field(default_factory=FacialIdentitySpec)
    appearance: AppearanceControlsSpec = field(default_factory=AppearanceControlsSpec)
    head_surface_rbf: SurfaceResidualField = field(default_factory=SurfaceResidualField)
    body_surface_rbf: SurfaceResidualField = field(default_factory=SurfaceResidualField)
    confidence: CharacterFitConfidence = field(default_factory=CharacterFitConfidence)
    provenance: CharacterFitProvenance = field(default_factory=CharacterFitProvenance)
    fusion_diagnostics: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ProfileValidationError(
                f"Unsupported schema_version={self.schema_version} (expected {SCHEMA_VERSION})"
            )
        check_adult_age(self.age_years, "profile.age_years")
        if not _is_finite(self.height_m) or not (MIN_ADULT_HEIGHT_M <= self.height_m <= MAX_ADULT_HEIGHT_M):
            raise ProfileValidationError(
                f"height_m={self.height_m} outside [{MIN_ADULT_HEIGHT_M}, {MAX_ADULT_HEIGHT_M}] m"
            )
        if self.sex not in BIOLOGICAL_SEX_VALUES:
            raise ProfileValidationError(f"Unknown sex={self.sex!r}")
        if self.ancestry not in ANCESTRY_CLUSTERS:
            raise ProfileValidationError(f"Unknown ancestry={self.ancestry!r}")
        if not _is_finite(self.skeletal_frame_scale) or not (0.75 <= self.skeletal_frame_scale <= 1.35):
            raise ProfileValidationError(f"skeletal_frame_scale={self.skeletal_frame_scale} outside [0.75, 1.35]")
        if not _is_finite(self.body_fat_fraction) or not (0.03 <= self.body_fat_fraction <= 0.65):
            raise ProfileValidationError(f"body_fat_fraction={self.body_fat_fraction} outside [0.03, 0.65]")
        if not _is_finite(self.skeletal_muscle_mass_index) or not (4.5 <= self.skeletal_muscle_mass_index <= 14.0):
            raise ProfileValidationError(
                f"skeletal_muscle_mass_index={self.skeletal_muscle_mass_index} outside [4.5, 14.0]"
            )
        self.phenotype.validate()
        self.estimated_snps.validate()
        self.facial_identity.validate()
        self.appearance.validate()
        self.head_surface_rbf.validate(MAX_HEAD_RBF_ANCHORS)
        self.body_surface_rbf.validate(MAX_BODY_RBF_ANCHORS)
        self.confidence.validate()

    def to_body_genome_dict(self) -> Dict[str, Any]:
        """Projects profile into `bs::BodyGenome` field structure."""
        self.validate()
        return {
            "preset_id": self.profile_id,
            "age_years": round(self.age_years, 2),
            "height_m": round(self.height_m, 4),
            "sex": "BiologicalSex::Male" if self.sex == "male" else "BiologicalSex::Female",
            "ancestry": f"AncestryCluster::{self.ancestry}",
            "skeletal_frame_scale": round(clamp(self.skeletal_frame_scale, 0.80, 1.25), 4),
            "skin_melanin_fraction": round(clamp(self.appearance.skin_eumelanin_01, 0.01, 0.43), 4),
            "iris_color": f"IrisColorPreset::{self.appearance.iris_color}",
            "iris_stromal_melanin": round(clamp(self.appearance.iris_stromal_melanin_01, 0.01, 1.0), 4),
            "hair_curl": f"HairCurlClass::{self.appearance.hair_curl}",
            "metabolic": {
                "body_fat_fraction": round(self.body_fat_fraction, 4),
                "skeletal_muscle_mass_index": round(self.skeletal_muscle_mass_index, 3),
            },
            "phenotype": asdict(self.phenotype),
        }

    def to_human_genotype_dict(self) -> Dict[str, Any]:
        """Projects profile into `bs::HumanGenotype` field structure."""
        self.validate()
        base_h = 1.78 if self.sex == "male" else 1.65
        base_smmi = 9.2 if self.sex == "male" else 7.2
        base_bf = 0.16 if self.sex == "male" else 0.23
        return {
            "preset_id": self.profile_id,
            "display_name": self.display_label,
            "ancestry": f"AncestryCluster::{self.ancestry}",
            "sex": "BiologicalSex::Male" if self.sex == "male" else "BiologicalSex::Female",
            "age_years": round(self.age_years, 2),
            "height_m": round(self.height_m, 4),
            "snps": asdict(self.estimated_snps),
            "markings": {
                "uv_tan_01": round(self.appearance.uv_tan_01, 4),
                "freckle_expression_01": round(self.appearance.freckle_expression_01, 4),
                "eyebrow_scar_01": round(self.appearance.eyebrow_scar_01, 4),
                "cheek_burn_scar_01": round(self.appearance.cheek_burn_scar_01, 4),
                "forearm_grime_01": 0.0,
            },
            "polygenic_height_z": round(clamp((self.height_m - base_h) / 0.068, -2.5, 2.5), 3),
            "polygenic_muscle_z": round(clamp((self.skeletal_muscle_mass_index - base_smmi) / 1.1, -2.5, 2.5), 3),
            "polygenic_adiposity_z": round(clamp((self.body_fat_fraction - base_bf) / 0.065, -2.5, 2.5), 3),
            "polygenic_frame_z": round(clamp((self.skeletal_frame_scale - 1.0) / 0.08, -2.5, 2.5), 3),
            "beard_grooming_01": round(self.appearance.beard_grooming_01 if self.sex == "male" else 0.0, 4),
        }

    def to_appearance_controls_dict(self) -> Dict[str, Any]:
        """Projects profile into `bs::AppearanceControlsSpec` (`core/appearance_controls.h`) + `FitAppearanceEstimate`."""
        self.validate()
        pubic_preset_map = {
            "natural_adult": "natural_triangle",
            "trimmed": "trimmed_neat",
            "sparse": "sparse_senescent",
            "shaved_smooth": "bare_shaved",
        }
        ax_shaved_map = {
            "natural_adult": 0.0,
            "trimmed": 0.25,
            "sparse": 0.0,
            "shaved_smooth": 1.0,
        }
        return {
            "appearance_controls_spec": {
                "scalp_hair": {
                    "curl_class": self.appearance.hair_curl,
                    "tip_sun_bleach_01": round(clamp(self.appearance.hair_root_to_tip_lightness_delta / 25.0, 0.0, 1.0), 4),
                },
                "skin_micro": {
                    "freckle_density_01": round(self.appearance.freckle_expression_01, 4),
                    "tan_intensity_01": round(self.appearance.uv_tan_01, 4),
                    "scar_intensity_01": round(max(self.appearance.eyebrow_scar_01, self.appearance.cheek_burn_scar_01), 4),
                },
                "body_hair": {
                    "eyebrows": {"density_01": round(self.appearance.eyebrow_density_01, 4)},
                    "axillary": {"shaved_01": ax_shaved_map[self.appearance.body_hair_style]},
                },
                "pubic_hair": {
                    "shape_preset": pubic_preset_map[self.appearance.body_hair_style],
                },
                "face_micro": {
                    "canthal_tilt_deg": round(clamp(2.0 + self.facial_identity.eye_tilt * 6.0, -8.0, 10.0), 2),
                    "upper_lip_fullness": round(clamp(0.50 + 0.40 * self.facial_identity.upper_lip_fullness, 0.0, 1.0), 4),
                    "lower_lip_fullness": round(clamp(0.55 + 0.40 * self.facial_identity.lower_lip_fullness, 0.0, 1.0), 4),
                    "ear_protrusion_deg": round(clamp(self.appearance.ear_flare_deg - 24.0, -10.0, 20.0), 2),
                    "cheekbone_prominence": round(clamp(0.50 + 0.40 * self.facial_identity.cheekbone_width, 0.0, 1.0), 4),
                    "jaw_width_scale": round(clamp(1.0 + 0.22 * self.facial_identity.jaw_width, 0.75, 1.25), 4),
                    "chin_projection_mm": round(clamp(self.facial_identity.chin_projection * 10.0, -12.0, 12.0), 2),
                },
            },
            "fit_appearance": asdict(self.appearance),
            "facial_identity": asdict(self.facial_identity),
        }

    def to_studio_render_cli_args(
        self,
        *,
        out_png: str = "fitted_preview.png",
        target: str = "FullSkeleton206",
        include_full_layers: bool = True,
    ) -> List[str]:
        """Emits validated CLI flags matching `tools/native_studio_render/studio_render/studio_render_cli.cpp`."""
        self.validate()
        args = [
            "--target", target,
            "--out", out_png,
            "--age", f"{self.age_years:.1f}",
            "--sex", self.sex,
            "--fat", f"{clamp(self.body_fat_fraction, 0.06, 0.50):.4f}",
            "--smmi", f"{clamp(self.skeletal_muscle_mass_index, 4.5, 14.0):.2f}",
            "--melanin", f"{clamp(self.appearance.skin_eumelanin_01, 0.014, 0.46):.4f}",
            "--freckles", f"{clamp(self.appearance.freckle_expression_01, 0.0, 1.0):.3f}",
            "--gynoid", f"{self.phenotype.gynoid_android_bias:.3f}",
            "--waist-taper", f"{self.phenotype.waist_taper_bias:.3f}",
            "--glute-scale", f"{self.phenotype.gluteal_projection_scale:.3f}",
            "--thigh-scale", f"{self.phenotype.thigh_fullness_scale:.3f}",
            "--ear-flare", f"{self.appearance.ear_flare_deg:.1f}",
            "--nasal-hump", f"{self.appearance.nasal_hump:.3f}",
            "--nasal-width", f"{self.appearance.nasal_width:.3f}",
            "--nasal-tip-rot", f"{self.appearance.nasal_tip_rot_deg:.1f}",
        ]
        if self.sex == "female":
            args += [
                "--breast-scale", f"{self.phenotype.breast_volume_scale:.3f}",
                "--breast-ptosis", f"{self.phenotype.breast_ptosis_bias:.3f}",
                "--breast-upper-pole", f"{self.phenotype.breast_upper_pole_bias:.3f}",
            ]
        if self.appearance.hairstyle_slug and self.appearance.hairstyle_slug != "auto":
            args += ["--hairstyle", self.appearance.hairstyle_slug]
        if self.sex == "male" and self.appearance.beard_grooming_01 > 0.02:
            args += ["--beard", f"{self.appearance.beard_grooming_01:.3f}"]
        if include_full_layers:
            args += [
                "--muscles", "all",
                "--adipose", "all",
                "--skin", "all",
                "--face", "all",
                "--hair", "all",
                "--extremities", "all",
            ]
        return args

    def to_cpp_preset_stub(self) -> str:
        """Generates an English-ASCII C++26 preset initializer for `src/core/character_fit_profile.h`."""
        self.validate()
        fn_slug = sanitize_cpp_identifier(self.profile_id)
        sex_cpp = "BiologicalSex::Male" if self.sex == "male" else "BiologicalSex::Female"
        mask_terms = []
        if "algorithmic_cv" in self.provenance.active_backends:
            mask_terms.append("FitBackendMask::AlgorithmicCV")
        if "vlm" in self.provenance.active_backends:
            mask_terms.append("FitBackendMask::VLM")
        if "mesh3d" in self.provenance.active_backends:
            mask_terms.append("FitBackendMask::Mesh3D")
        mask_expr = " | ".join(mask_terms) if mask_terms else "FitBackendMask::None"

        lines = [
            "// SPDX-License-Identifier: AGPL-3.0-only",
            "// Auto-generated by tools/photo_to_model/pipeline.py (strictly adult 18-95y).",
            "#pragma once",
            "",
            '#include "core/character_fit_profile.h"',
            "",
            "namespace bs {",
            "",
            f"[[nodiscard]] inline CharacterFitProfile make_fitted_profile_{fn_slug}() {{",
            "  CharacterFitProfile p{};",
            f'  p.profile_id = "{fn_slug}";',
            f'  p.display_label = "{self.display_label.replace(chr(34), "")}";',
            f"  p.age_years = {self.age_years:.2f};",
            f"  p.height_m = {self.height_m:.4f};",
            f"  p.sex = {sex_cpp};",
            f"  p.ancestry = AncestryCluster::{self.ancestry};",
            f"  p.skeletal_frame_scale = {self.skeletal_frame_scale:.4f};",
            f"  p.body_fat_fraction = {self.body_fat_fraction:.4f};",
            f"  p.skeletal_muscle_mass_index = {self.skeletal_muscle_mass_index:.3f};",
            "",
            "  // BodyPhenotypeParams",
            f"  p.phenotype.gynoid_android_bias = {self.phenotype.gynoid_android_bias:.4f};",
            f"  p.phenotype.waist_taper_bias = {self.phenotype.waist_taper_bias:.4f};",
            f"  p.phenotype.gluteal_projection_scale = {self.phenotype.gluteal_projection_scale:.4f};",
            f"  p.phenotype.thigh_fullness_scale = {self.phenotype.thigh_fullness_scale:.4f};",
            f"  p.phenotype.breast_volume_scale = {self.phenotype.breast_volume_scale:.4f};",
            f"  p.phenotype.breast_ptosis_bias = {self.phenotype.breast_ptosis_bias:.4f};",
            f"  p.phenotype.breast_upper_pole_bias = {self.phenotype.breast_upper_pole_bias:.4f};",
            "",
            "  // AppearanceControlsSpec",
            f'  p.appearance.hairstyle_slug = "{self.appearance.hairstyle_slug}";',
            f"  p.appearance.hair_curl = HairCurlClass::{self.appearance.hair_curl};",
            f"  p.appearance.hair_eumelanin_01 = {self.appearance.hair_eumelanin_01:.4f}f;",
            f"  p.appearance.hair_pheomelanin_01 = {self.appearance.hair_pheomelanin_01:.4f}f;",
            f"  p.appearance.hair_graying_01 = {self.appearance.hair_graying_01:.4f}f;",
            f"  p.appearance.body_hair_style = {BODY_HAIR_TO_CPP[self.appearance.body_hair_style]};",
            f"  p.appearance.iris_color = IrisColorPreset::{self.appearance.iris_color};",
            f"  p.appearance.iris_stromal_melanin_01 = {self.appearance.iris_stromal_melanin_01:.4f}f;",
            f"  p.appearance.skin_ita_deg = {self.appearance.skin_ita_deg:.2f}f;",
            f"  p.appearance.fitzpatrick_type = {self.appearance.fitzpatrick_type}u;",
            f"  p.appearance.skin_eumelanin_01 = {self.appearance.skin_eumelanin_01:.4f}f;",
            f"  p.appearance.skin_pheomelanin_01 = {self.appearance.skin_pheomelanin_01:.4f}f;",
            f"  p.appearance.freckle_expression_01 = {self.appearance.freckle_expression_01:.4f}f;",
            f"  p.appearance.uv_tan_01 = {self.appearance.uv_tan_01:.4f}f;",
            f"  p.appearance.ear_flare_deg = {self.appearance.ear_flare_deg:.2f}f;",
            f"  p.appearance.nasal_hump = {self.appearance.nasal_hump:.4f}f;",
            f"  p.appearance.nasal_width = {self.appearance.nasal_width:.4f}f;",
            f"  p.appearance.nasal_tip_rot_deg = {self.appearance.nasal_tip_rot_deg:.2f}f;",
            "",
            "  // Craniofacial Identity Axes",
        ]
        for axis in FACIAL_IDENTITY_AXES:
            val = getattr(self.facial_identity, axis)
            if abs(val) > 1e-4:
                lines.append(f"  p.facial_identity.{axis} = {val:.4f}f;")
        lines += [
            "",
            "  // Provenance and Confidence",
            f"  p.provenance.active_backends = {mask_expr};",
            f"  p.provenance.adult_age_verified = {'true' if self.provenance.adult_age_verified else 'false'};",
            f"  p.confidence.overall = {self.confidence.overall:.4f}f;",
            "  return p;",
            "}",
            "",
            "}  // namespace bs",
            "",
        ]
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        self.validate()
        d = asdict(self)
        d["engine_exports"] = {
            "body_genome": self.to_body_genome_dict(),
            "human_genotype": self.to_human_genotype_dict(),
            "appearance_controls": self.to_appearance_controls_dict(),
            "studio_render_cli_args": self.to_studio_render_cli_args(),
        }
        return d

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=True)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CharacterFitProfile":
        def _load_rbf(raw: Optional[Dict[str, Any]]) -> SurfaceResidualField:
            if not raw:
                return SurfaceResidualField()
            anchors = [RbfControlPointDelta(**a) for a in raw.get("anchors", [])]
            return SurfaceResidualField(
                enabled=bool(raw.get("enabled", False)),
                bilateral_symmetric=bool(raw.get("bilateral_symmetric", True)),
                default_support_radius_m=float(raw.get("default_support_radius_m", 0.065)),
                max_displacement_mm=float(raw.get("max_displacement_mm", 25.0)),
                rms_fit_error_mm=float(raw.get("rms_fit_error_mm", 0.0)),
                anchors=anchors,
            )

        prof = cls(
            schema_version=int(data.get("schema_version", SCHEMA_VERSION)),
            profile_id=str(data.get("profile_id", "fitted_adult_01")),
            display_label=str(data.get("display_label", "Fitted Adult Profile")),
            age_years=float(data["age_years"]),
            height_m=float(data.get("height_m", 1.74)),
            sex=str(data.get("sex", "female")),
            ancestry=str(data.get("ancestry", "NorthernNortheasternEuropean")),
            skeletal_frame_scale=float(data.get("skeletal_frame_scale", 1.0)),
            body_fat_fraction=float(data.get("body_fat_fraction", 0.20)),
            skeletal_muscle_mass_index=float(data.get("skeletal_muscle_mass_index", 7.8)),
            phenotype=BodyPhenotypeSpec(**data.get("phenotype", {})),
            estimated_snps=SnpPanelEstimate(**data.get("estimated_snps", {})),
            facial_identity=FacialIdentitySpec(**data.get("facial_identity", {})),
            appearance=AppearanceControlsSpec(**data.get("appearance", {})),
            head_surface_rbf=_load_rbf(data.get("head_surface_rbf")),
            body_surface_rbf=_load_rbf(data.get("body_surface_rbf")),
            confidence=CharacterFitConfidence(**data.get("confidence", {})),
            provenance=CharacterFitProvenance(**data.get("provenance", {})),
            fusion_diagnostics=dict(data.get("fusion_diagnostics", {})),
        )
        prof.validate()
        return prof

    @classmethod
    def from_json(cls, payload: str) -> "CharacterFitProfile":
        return cls.from_dict(json.loads(payload))
