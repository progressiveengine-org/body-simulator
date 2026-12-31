# SPDX-License-Identifier: AGPL-3.0-only
"""Confidence-Weighted Inverse-Variance Bayesian Fusion across {algorithmic_cv, vlm, mesh3d}.

Domain authority principles:
  - `mesh3d` carries highest authority for 3D bone/contour geometry (craniofacial morphs,
    body somatotype, skeletal frame scale, axial circumferences, and C2 RBF surface deltas).
  - `algorithmic_cv` carries highest authority for calibrated colorimetric / optical traits
    (Del Bino ITA deg, epidermal eumelanin/pheomelanin, iris ring color, scalp hair root/tip
    color, and high-pass freckle contrast).
  - `vlm` carries highest authority for semantic traits (apparent adult age, biological sex,
    ancestry cluster, hairstyle slug, hair curl class, graying, facial/body hair grooming,
    and localized scars).

Enforces strict adult-only (18.0-95.0 years) invariants prior to and after fusion.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .schema import (
    ANCESTRY_CLUSTERS,
    AdultAgeInvariantError,
    AppearanceControlsSpec,
    BIOLOGICAL_SEX_VALUES,
    BODY_HAIR_STYLES,
    BackendObservation,
    BodyPhenotypeSpec,
    CharacterFitConfidence,
    CharacterFitProfile,
    CharacterFitProvenance,
    FACIAL_IDENTITY_AXES,
    FacialIdentitySpec,
    HAIR_CURL_CLASSES,
    HAIRSTYLE_SLUGS,
    IRIS_COLOR_PRESETS,
    PIPELINE_VERSION,
    ScalarEstimate,
    SurfaceResidualField,
    check_adult_age,
    clamp,
    eumelanin_to_ita_deg,
    infer_snps_from_phenotype,
    ita_deg_to_eumelanin,
    ita_deg_to_fitzpatrick,
)

# Domain authority matrix A(domain, backend) in [0.0, 1.0]
DOMAIN_AUTHORITY: Dict[str, Dict[str, float]] = {
    "3d_head_geometry": {"mesh3d": 0.96, "algorithmic_cv": 0.52, "vlm": 0.42},
    "3d_body_geometry": {"mesh3d": 0.96, "algorithmic_cv": 0.58, "vlm": 0.48},
    "skin_chromophores": {"algorithmic_cv": 0.94, "vlm": 0.60, "mesh3d": 0.10},
    "iris_appearance": {"algorithmic_cv": 0.92, "vlm": 0.72, "mesh3d": 0.05},
    "hair_chromophores": {"algorithmic_cv": 0.90, "vlm": 0.68, "mesh3d": 0.05},
    "semantic_demographics": {"vlm": 0.92, "mesh3d": 0.55, "algorithmic_cv": 0.35},
    "semantic_appearance": {"vlm": 0.92, "algorithmic_cv": 0.62, "mesh3d": 0.10},
    "freckle_chromophores": {"algorithmic_cv": 0.80, "vlm": 0.84, "mesh3d": 0.05},
}

# Scalar parameter specs: key -> (neutral_default, weak_prior_sigma, lo, hi, domain, default_obs_sigma)
SCALAR_SPECS: Dict[str, Tuple[float, float, float, float, str, float]] = {
    "age_years": (25.0, 45.0, 18.0, 95.0, "semantic_demographics", 5.0),
    "height_m": (1.72, 0.35, 1.30, 2.35, "semantic_demographics", 0.06),
    "skeletal_frame_scale": (1.00, 0.35, 0.75, 1.35, "3d_body_geometry", 0.06),
    "body_fat_fraction": (0.21, 0.30, 0.03, 0.65, "3d_body_geometry", 0.055),
    "skeletal_muscle_mass_index": (7.8, 3.5, 4.5, 14.0, "3d_body_geometry", 0.85),
    "skin_ita_deg": (50.0, 80.0, -58.0, 68.0, "skin_chromophores", 7.0),
    "skin_eumelanin_01": (0.060, 0.35, 0.010, 0.450, "skin_chromophores", 0.035),
    "skin_pheomelanin_01": (0.045, 0.20, 0.010, 0.200, "skin_chromophores", 0.030),
    "freckle_expression_01": (0.15, 0.70, 0.0, 1.0, "freckle_chromophores", 0.16),
    "uv_tan_01": (0.12, 0.70, 0.0, 1.0, "semantic_appearance", 0.20),
    "eyebrow_scar_01": (0.0, 0.50, 0.0, 1.0, "semantic_appearance", 0.15),
    "cheek_burn_scar_01": (0.0, 0.50, 0.0, 1.0, "semantic_appearance", 0.15),
    "iris_stromal_melanin_01": (0.10, 0.70, 0.01, 1.0, "iris_appearance", 0.12),
    "hair_eumelanin_01": (0.32, 0.70, 0.02, 0.98, "hair_chromophores", 0.12),
    "hair_pheomelanin_01": (0.14, 0.70, 0.00, 0.95, "hair_chromophores", 0.14),
    "hair_graying_01": (0.0, 0.60, 0.0, 1.0, "semantic_appearance", 0.14),
    "hair_root_to_tip_lightness_delta": (0.0, 25.0, -35.0, 35.0, "hair_chromophores", 5.0),
    "eyebrow_density_01": (0.65, 0.60, 0.0, 1.0, "semantic_appearance", 0.16),
    "beard_grooming_01": (0.0, 0.50, 0.0, 1.0, "semantic_appearance", 0.14),
    "ear_flare_deg": (24.0, 20.0, 12.0, 46.0, "3d_head_geometry", 5.0),
    "nasal_hump": (0.0, 1.2, -1.0, 1.0, "3d_head_geometry", 0.25),
    "nasal_width": (0.0, 1.2, -1.0, 1.0, "3d_head_geometry", 0.25),
    "nasal_tip_rot_deg": (0.0, 18.0, -18.0, 18.0, "3d_head_geometry", 4.5),
    # Body phenotype traits
    "body.gynoid_android_bias": (0.0, 1.4, -1.0, 1.0, "3d_body_geometry", 0.22),
    "body.waist_taper_bias": (0.0, 1.4, -1.0, 1.0, "3d_body_geometry", 0.22),
    "body.gluteal_projection_scale": (1.0, 0.60, 0.65, 1.55, "3d_body_geometry", 0.14),
    "body.thigh_fullness_scale": (1.0, 0.50, 0.75, 1.35, "3d_body_geometry", 0.12),
    "body.breast_volume_scale": (1.0, 0.80, 0.45, 2.00, "3d_body_geometry", 0.20),
    "body.breast_ptosis_bias": (0.0, 1.2, -0.50, 1.50, "3d_body_geometry", 0.25),
    "body.breast_upper_pole_bias": (0.0, 1.2, -1.0, 1.0, "3d_body_geometry", 0.28),
}

for _axis in FACIAL_IDENTITY_AXES:
    _lo = 0.0 if _axis == "epicanthus_fold" else -1.0
    SCALAR_SPECS[f"facial.{_axis}"] = (0.0, 1.4, _lo, 1.0, "3d_head_geometry", 0.25)

CATEGORY_SPECS: Dict[str, Tuple[str, Tuple[str, ...], str]] = {
    "sex": ("female", BIOLOGICAL_SEX_VALUES, "semantic_demographics"),
    "ancestry": ("NorthernNortheasternEuropean", ANCESTRY_CLUSTERS, "semantic_demographics"),
    "iris_color": ("Blue", IRIS_COLOR_PRESETS, "iris_appearance"),
    "hair_curl": ("Type1B", HAIR_CURL_CLASSES, "semantic_appearance"),
    "hairstyle_slug": ("auto", HAIRSTYLE_SLUGS, "semantic_appearance"),
    "body_hair_style": ("natural_adult", BODY_HAIR_STYLES, "semantic_appearance"),
}

VECTOR_SPECS: Dict[str, Tuple[List[float], str]] = {
    "iris_rgb_srgb": ([0.34, 0.45, 0.56], "iris_appearance"),
    "hair_root_rgb_srgb": ([0.38, 0.29, 0.18], "hair_chromophores"),
    "hair_tip_rgb_srgb": ([0.46, 0.36, 0.23], "hair_chromophores"),
}


def _authority(domain: str, backend_name: str) -> float:
    return float(DOMAIN_AUTHORITY.get(domain, {}).get(backend_name, 0.50))


def _fuse_scalar(
    key: str,
    estimates: List[ScalarEstimate],
    conflicts: List[Dict[str, Any]],
) -> Tuple[float, float, Dict[str, Any]]:
    """Inverse-variance Bayesian Gaussian fusion with conflict detection."""
    mu0, sig0, lo, hi, domain, def_sig = SCALAR_SPECS[key]
    if not estimates:
        return mu0, 0.0, {"sources": [], "posterior_sigma": sig0}

    # Check pairwise disagreement among backends
    conflict_penalty = 1.0
    if len(estimates) >= 2:
        for i in range(len(estimates)):
            for j in range(i + 1, len(estimates)):
                ei, ej = estimates[i], estimates[j]
                ref_sig = max(ei.sigma or def_sig, ej.sigma or def_sig)
                diff = abs(ei.value - ej.value)
                if diff > 2.2 * ref_sig:
                    conflicts.append(
                        {
                            "parameter": key,
                            "domain": domain,
                            "backend_a": ei.source,
                            "value_a": round(ei.value, 4),
                            "backend_b": ej.source,
                            "value_b": round(ej.value, 4),
                            "delta_sigma": round(diff / max(1e-6, ref_sig), 2),
                        }
                    )
                    conflict_penalty = min(conflict_penalty, 0.78)

    tau_prior = 1.0 / max(1e-9, sig0 * sig0)
    num = tau_prior * mu0
    den = tau_prior
    weights_diag: Dict[str, float] = {}
    max_obs_conf = 0.0

    for est in estimates:
        est.validate(key)
        auth = _authority(domain, est.source)
        eff_c = clamp(est.confidence, 0.02, 1.0)
        sig_b = est.sigma if est.sigma is not None else def_sig
        # Precision tau_b = A(d, b) * c_b^2 / sigma_b^2
        tau_b = (auth * eff_c * eff_c) / max(1e-9, sig_b * sig_b)
        num += tau_b * est.value
        den += tau_b
        weights_diag[est.source] = round(tau_b, 4)
        max_obs_conf = max(max_obs_conf, auth * eff_c)

    mu_post = clamp(num / den, lo, hi)
    sig_post = math.sqrt(1.0 / den)
    info_gain = clamp(1.0 - (tau_prior / den), 0.0, 1.0)
    # Posterior confidence blends information gain, peak authority-weighted confidence, and conflict penalty
    post_conf = clamp((0.45 * info_gain + 0.55 * max_obs_conf) * conflict_penalty, 0.0, 0.99)
    return mu_post, post_conf, {
        "sources": [e.source for e in estimates],
        "precisions": weights_diag,
        "posterior_sigma": round(sig_post, 4),
    }


def _fuse_category(
    key: str,
    observations: Sequence[BackendObservation],
    conflicts: List[Dict[str, Any]],
) -> Tuple[str, float, Dict[str, float]]:
    """Authority-weighted Bayesian categorical pooling across backends."""
    default_val, allowed, domain = CATEGORY_SPECS[key]
    cats = [obs.categories[key] for obs in observations if key in obs.categories]
    if not cats:
        return default_val, 0.0, {}

    scores: Dict[str, float] = {}
    total_w = 0.0
    for est in cats:
        est.validate(allowed, key)
        auth = _authority(domain, est.source)
        w = auth * clamp(est.confidence, 0.02, 1.0)
        if est.distribution:
            for label, prob in est.distribution.items():
                if label in allowed:
                    scores[label] = scores.get(label, 0.0) + w * float(prob)
        else:
            scores[est.value] = scores.get(est.value, 0.0) + w
        total_w += w

    if len(cats) >= 2:
        unique_top = {c.value for c in cats}
        if len(unique_top) > 1:
            conflicts.append(
                {
                    "parameter": key,
                    "domain": domain,
                    "disagreeing_backends": {c.source: c.value for c in cats},
                }
            )

    best_label = max(scores.items(), key=lambda kv: kv[1])[0]
    posterior = {k: round(v / max(1e-9, total_w), 4) for k, v in scores.items()}
    margin = scores[best_label] / max(1e-9, total_w)
    max_w = max(_authority(domain, c.source) * c.confidence for c in cats)
    conf = clamp(margin * clamp(max_w, 0.25, 0.99), 0.0, 0.99)
    return best_label, conf, posterior


def _fuse_vector(
    key: str,
    observations: Sequence[BackendObservation],
) -> Tuple[List[float], float]:
    """Authority- and confidence-weighted linear RGB vector fusion."""
    default_vec, domain = VECTOR_SPECS[key]
    vecs = [(obs.backend_name, obs.vectors[key][0], obs.vectors[key][1]) for obs in observations if key in obs.vectors]
    if not vecs:
        return list(default_vec), 0.0

    acc = [0.0, 0.0, 0.0]
    w_sum = 0.0
    max_c = 0.0
    for b_name, rgb, conf in vecs:
        auth = _authority(domain, b_name)
        w = auth * clamp(conf, 0.02, 1.0) ** 2
        for i in range(3):
            acc[i] += w * clamp(float(rgb[i]), 0.0, 1.0)
        w_sum += w
        max_c = max(max_c, auth * conf)

    fused = [round(clamp(c / max(1e-9, w_sum), 0.0, 1.0), 4) for c in acc]
    return fused, clamp(max_c, 0.0, 0.98)


def fuse_observations(
    observations: Sequence[BackendObservation],
    *,
    profile_id: str = "fitted_adult_01",
    display_label: str = "Fitted Adult Profile",
    explicit_age_years: Optional[float] = None,
    explicit_sex: Optional[str] = None,
    explicit_height_m: Optional[float] = None,
) -> CharacterFitProfile:
    """Fuses `{algorithmic_cv, vlm, mesh3d}` observations into a validated `CharacterFitProfile`."""
    # 1. Pre-fusion hard adult-only invariant audit across all raw observations
    adult_verified = False
    for obs in observations:
        if obs.adult_age_flag is False:
            raise AdultAgeInvariantError(
                f"Rejected: backend '{obs.backend_name}' reported adult_age_flag=False."
            )
        if obs.adult_age_flag is True:
            adult_verified = True
        if "age_years" in obs.scalars:
            check_adult_age(obs.scalars["age_years"].value, f"{obs.backend_name}.age_years")
            adult_verified = True

    if explicit_age_years is not None:
        check_adult_age(explicit_age_years, "explicit_age_years")
        adult_verified = True

    conflicts: List[Dict[str, Any]] = []
    scalar_values: Dict[str, float] = {}
    scalar_confs: Dict[str, float] = {}
    scalar_trace: Dict[str, Any] = {}

    for key in SCALAR_SPECS:
        ests = [obs.scalars[key] for obs in observations if key in obs.scalars]
        val, conf, trace = _fuse_scalar(key, ests, conflicts)
        scalar_values[key] = val
        scalar_confs[key] = conf
        if ests:
            scalar_trace[key] = trace

    # Explicit user overrides (e.g. known adult age, sex, or measured height)
    if explicit_age_years is not None:
        scalar_values["age_years"] = float(explicit_age_years)
        scalar_confs["age_years"] = 0.99
    if explicit_height_m is not None:
        scalar_values["height_m"] = clamp(float(explicit_height_m), 1.30, 2.35)
        scalar_confs["height_m"] = 0.99

    cat_values: Dict[str, str] = {}
    cat_confs: Dict[str, float] = {}
    cat_posteriors: Dict[str, Dict[str, float]] = {}
    for key in CATEGORY_SPECS:
        val, conf, post = _fuse_category(key, observations, conflicts)
        cat_values[key] = val
        cat_confs[key] = conf
        if post:
            cat_posteriors[key] = post

    if explicit_sex is not None:
        s_low = explicit_sex.strip().lower()
        if s_low not in BIOLOGICAL_SEX_VALUES:
            raise ValueError(f"explicit_sex must be 'male' or 'female', got {explicit_sex!r}")
        cat_values["sex"] = s_low
        cat_confs["sex"] = 0.99

    iris_rgb, iris_rgb_c = _fuse_vector("iris_rgb_srgb", observations)
    hair_root_rgb, hair_root_c = _fuse_vector("hair_root_rgb_srgb", observations)
    hair_tip_rgb, hair_tip_c = _fuse_vector("hair_tip_rgb_srgb", observations)

    # Reconcile skin ITA <-> eumelanin consistency if only one was supplied
    has_ita = scalar_confs["skin_ita_deg"] > 0.0
    has_eum = scalar_confs["skin_eumelanin_01"] > 0.0
    if has_ita and not has_eum:
        scalar_values["skin_eumelanin_01"] = ita_deg_to_eumelanin(scalar_values["skin_ita_deg"], scalar_values["uv_tan_01"])
        scalar_confs["skin_eumelanin_01"] = scalar_confs["skin_ita_deg"] * 0.95
    elif has_eum and not has_ita:
        scalar_values["skin_ita_deg"] = eumelanin_to_ita_deg(scalar_values["skin_eumelanin_01"], scalar_values["uv_tan_01"])
        scalar_confs["skin_ita_deg"] = scalar_confs["skin_eumelanin_01"] * 0.95
    fitz_type = ita_deg_to_fitzpatrick(scalar_values["skin_ita_deg"])

    # Sex-consistent facial hair grooming
    beard_val = scalar_values["beard_grooming_01"] if cat_values["sex"] == "male" else 0.0

    # Build FacialIdentitySpec & BodyPhenotypeSpec
    facial_kwargs = {axis: round(scalar_values[f"facial.{axis}"], 4) for axis in FACIAL_IDENTITY_AXES}
    facial_spec = FacialIdentitySpec(**facial_kwargs)

    pheno_spec = BodyPhenotypeSpec(
        gynoid_android_bias=round(scalar_values["body.gynoid_android_bias"], 4),
        waist_taper_bias=round(scalar_values["body.waist_taper_bias"], 4),
        gluteal_projection_scale=round(scalar_values["body.gluteal_projection_scale"], 4),
        thigh_fullness_scale=round(scalar_values["body.thigh_fullness_scale"], 4),
        breast_volume_scale=round(scalar_values["body.breast_volume_scale"], 4),
        breast_ptosis_bias=round(scalar_values["body.breast_ptosis_bias"], 4),
        breast_upper_pole_bias=round(scalar_values["body.breast_upper_pole_bias"], 4),
    )

    appearance = AppearanceControlsSpec(
        hairstyle_slug=cat_values["hairstyle_slug"],
        hair_curl=cat_values["hair_curl"],
        hair_eumelanin_01=round(scalar_values["hair_eumelanin_01"], 4),
        hair_pheomelanin_01=round(scalar_values["hair_pheomelanin_01"], 4),
        hair_graying_01=round(scalar_values["hair_graying_01"], 4),
        hair_root_rgb_srgb=hair_root_rgb,
        hair_tip_rgb_srgb=hair_tip_rgb,
        hair_root_to_tip_lightness_delta=round(scalar_values["hair_root_to_tip_lightness_delta"], 2),
        eyebrow_density_01=round(scalar_values["eyebrow_density_01"], 4),
        beard_grooming_01=round(beard_val, 4),
        body_hair_style=cat_values["body_hair_style"],
        iris_color=cat_values["iris_color"],
        iris_stromal_melanin_01=round(scalar_values["iris_stromal_melanin_01"], 4),
        iris_rgb_srgb=iris_rgb,
        skin_ita_deg=round(scalar_values["skin_ita_deg"], 2),
        fitzpatrick_type=fitz_type,
        skin_eumelanin_01=round(scalar_values["skin_eumelanin_01"], 4),
        skin_pheomelanin_01=round(scalar_values["skin_pheomelanin_01"], 4),
        freckle_expression_01=round(scalar_values["freckle_expression_01"], 4),
        uv_tan_01=round(scalar_values["uv_tan_01"], 4),
        eyebrow_scar_01=round(scalar_values["eyebrow_scar_01"], 4),
        cheek_burn_scar_01=round(scalar_values["cheek_burn_scar_01"], 4),
        ear_flare_deg=round(scalar_values["ear_flare_deg"], 2),
        nasal_hump=round(scalar_values["nasal_hump"], 4),
        nasal_width=round(scalar_values["nasal_width"], 4),
        nasal_tip_rot_deg=round(scalar_values["nasal_tip_rot_deg"], 2),
    )

    estimated_snps = infer_snps_from_phenotype(
        skin_eumelanin_01=appearance.skin_eumelanin_01,
        skin_pheomelanin_01=appearance.skin_pheomelanin_01,
        iris_color=appearance.iris_color,
        hair_eumelanin_01=appearance.hair_eumelanin_01,
        hair_pheomelanin_01=appearance.hair_pheomelanin_01,
        hair_curl=appearance.hair_curl,
        freckle_expression_01=appearance.freckle_expression_01,
        ancestry=cat_values["ancestry"],
        nose_bridge_height=facial_spec.nose_bridge_height,
        smmi=scalar_values["skeletal_muscle_mass_index"],
        body_fat_fraction=scalar_values["body_fat_fraction"],
        sex=cat_values["sex"],
    )

    # Select C2 Wendland RBF surface residual fields from 3D backend if available
    head_rbf = SurfaceResidualField(enabled=False)
    body_rbf = SurfaceResidualField(enabled=False)
    head_rbf_conf = 0.0
    body_rbf_conf = 0.0
    for obs in observations:
        if obs.head_surface_rbf is not None and obs.head_surface_rbf.enabled:
            head_rbf = obs.head_surface_rbf
            head_rbf_conf = clamp(0.94 - 0.04 * head_rbf.rms_fit_error_mm, 0.35, 0.96)
        if obs.body_surface_rbf is not None and obs.body_surface_rbf.enabled:
            body_rbf = obs.body_surface_rbf
            body_rbf_conf = clamp(0.94 - 0.025 * body_rbf.rms_fit_error_mm, 0.35, 0.96)

    # Aggregate per-domain confidence vector
    def _mean_nonzero(vals: Sequence[float]) -> float:
        nz = [v for v in vals if v > 1e-6]
        return round(sum(nz) / float(len(nz)), 4) if nz else 0.0

    cf_confs = [scalar_confs[f"facial.{ax}"] for ax in FACIAL_IDENTITY_AXES]
    body_confs = [
        scalar_confs["skeletal_frame_scale"],
        scalar_confs["body_fat_fraction"],
        scalar_confs["skeletal_muscle_mass_index"],
        scalar_confs["body.waist_taper_bias"],
        scalar_confs["body.gynoid_android_bias"],
        scalar_confs["body.gluteal_projection_scale"],
        scalar_confs["body.thigh_fullness_scale"],
    ]
    confidence = CharacterFitConfidence(
        demographics=_mean_nonzero([scalar_confs["age_years"], scalar_confs["height_m"], cat_confs["sex"], cat_confs["ancestry"]]),
        skin_chromophores=_mean_nonzero([scalar_confs["skin_ita_deg"], scalar_confs["skin_eumelanin_01"], scalar_confs["freckle_expression_01"]]),
        iris_appearance=_mean_nonzero([cat_confs["iris_color"], scalar_confs["iris_stromal_melanin_01"], iris_rgb_c]),
        hair_appearance=_mean_nonzero([cat_confs["hairstyle_slug"], cat_confs["hair_curl"], scalar_confs["hair_eumelanin_01"], hair_root_c, hair_tip_c]),
        craniofacial_geometry=_mean_nonzero(cf_confs),
        body_anthropometry=_mean_nonzero(body_confs),
        head_surface_rbf=round(head_rbf_conf, 4),
        body_surface_rbf=round(body_rbf_conf, 4),
    )
    confidence.overall = _mean_nonzero(
        [
            confidence.demographics,
            confidence.skin_chromophores,
            confidence.iris_appearance,
            confidence.hair_appearance,
            confidence.craniofacial_geometry,
            confidence.body_anthropometry,
            confidence.head_surface_rbf,
            confidence.body_surface_rbf,
        ]
    )

    # Provenance & privacy-safe source hashes
    prov = CharacterFitProvenance(
        active_backends=sorted({obs.backend_name for obs in observations}),
        pipeline_version=PIPELINE_VERSION,
        adult_age_verified=adult_verified,
        fusion_conflict_count=len(conflicts),
    )
    backend_diags: Dict[str, Any] = {}
    for obs in observations:
        if obs.backend_name == "algorithmic_cv":
            prov.cv_backend_tag = obs.provider_tag
        elif obs.backend_name == "vlm":
            prov.vlm_provider_tag = obs.provider_tag
        elif obs.backend_name == "mesh3d":
            prov.mesh3d_generator_tag = obs.provider_tag
        for hk, hv in obs.source_hashes.items():
            if hasattr(prov, hk):
                setattr(prov, hk, hv)
        backend_diags[obs.backend_name] = obs.diagnostics

    profile = CharacterFitProfile(
        profile_id=profile_id,
        display_label=display_label,
        age_years=round(scalar_values["age_years"], 2),
        height_m=round(scalar_values["height_m"], 4),
        sex=cat_values["sex"],
        ancestry=cat_values["ancestry"],
        skeletal_frame_scale=round(scalar_values["skeletal_frame_scale"], 4),
        body_fat_fraction=round(scalar_values["body_fat_fraction"], 4),
        skeletal_muscle_mass_index=round(scalar_values["skeletal_muscle_mass_index"], 3),
        phenotype=pheno_spec,
        estimated_snps=estimated_snps,
        facial_identity=facial_spec,
        appearance=appearance,
        head_surface_rbf=head_rbf,
        body_surface_rbf=body_rbf,
        confidence=confidence,
        provenance=prov,
        fusion_diagnostics={
            "conflicts": conflicts,
            "category_posteriors": cat_posteriors,
            "scalar_fusion_trace": scalar_trace,
            "backend_diagnostics": backend_diags,
        },
    )
    profile.validate()
    return profile
