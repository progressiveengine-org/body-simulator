# SPDX-License-Identifier: AGPL-3.0-only
"""Pluggable VLM Semantic & Anthropometric Extraction Backend for Photo-to-Model.

Provides:
  - Clinical-anthropometric structured prompt builder & JSON schema specification
  - Strict JSON response parser with markdown-fence stripping, enum alias normalization,
    physiological clamping, per-field confidence scoring, and HARD adult-only (18-95y)
    minor rejection (`AdultAgeInvariantError`)
  - Pluggable zero-dependency transports using Python stdlib (`urllib.request`):
      * `OfflineMockVLMProvider` (deterministic offline testing / demo)
      * `CachedReplayVLMProvider` (JSON cache / replay mode via `--vlm-json`)
      * `GeminiVLMProvider` (reads `GEMINI_API_KEY` from environment; zero hardcoded secrets)
      * `OpenAICompatVLMProvider` (OpenAI / Ollama / vLLM / llama.cpp `/v1/chat/completions`)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
import hashlib
import json
import mimetypes
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence
import urllib.error
import urllib.request

from ..schema import (
    ANCESTRY_CLUSTERS,
    AdultAgeInvariantError,
    BODY_HAIR_STYLES,
    BIOLOGICAL_SEX_VALUES,
    BackendObservation,
    CategoryEstimate,
    FACIAL_IDENTITY_AXES,
    HAIR_CURL_CLASSES,
    HAIRSTYLE_SLUGS,
    IRIS_COLOR_PRESETS,
    PIPELINE_VERSION,
    ProfileValidationError,
    ScalarEstimate,
    check_adult_age,
    clamp,
    ita_deg_to_eumelanin,
)

# Canonical JSON schema sent to structured-output VLMs.
VLM_OUTPUT_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["is_adult", "age_years", "sex"],
    "properties": {
        "is_adult": {"type": "boolean", "description": "True strictly iff the depicted subject appears >= 18 years old."},
        "age_years": {"type": "object", "properties": {"value": {"type": "number"}, "confidence": {"type": "number"}}},
        "sex": {"type": "object", "properties": {"value": {"type": "string", "enum": list(BIOLOGICAL_SEX_VALUES)}, "confidence": {"type": "number"}}},
        "ancestry": {"type": "object", "properties": {"value": {"type": "string", "enum": list(ANCESTRY_CLUSTERS)}, "confidence": {"type": "number"}}},
        "height_m": {"type": "object", "properties": {"value": {"type": "number"}, "confidence": {"type": "number"}}},
        "skeletal_frame_scale": {"type": "object", "properties": {"value": {"type": "number"}, "confidence": {"type": "number"}}},
        "body_fat_fraction": {"type": "object", "properties": {"value": {"type": "number"}, "confidence": {"type": "number"}}},
        "skeletal_muscle_mass_index": {"type": "object", "properties": {"value": {"type": "number"}, "confidence": {"type": "number"}}},
        "skin_ita_deg": {"type": "object", "properties": {"value": {"type": "number"}, "confidence": {"type": "number"}}},
        "fitzpatrick_type": {"type": "object", "properties": {"value": {"type": "integer"}, "confidence": {"type": "number"}}},
        "freckle_expression_01": {"type": "object", "properties": {"value": {"type": "number"}, "confidence": {"type": "number"}}},
        "uv_tan_01": {"type": "object", "properties": {"value": {"type": "number"}, "confidence": {"type": "number"}}},
        "eyebrow_scar_01": {"type": "object", "properties": {"value": {"type": "number"}, "confidence": {"type": "number"}}},
        "cheek_burn_scar_01": {"type": "object", "properties": {"value": {"type": "number"}, "confidence": {"type": "number"}}},
        "iris_color": {"type": "object", "properties": {"value": {"type": "string", "enum": list(IRIS_COLOR_PRESETS)}, "confidence": {"type": "number"}}},
        "hairstyle_slug": {"type": "object", "properties": {"value": {"type": "string", "enum": list(HAIRSTYLE_SLUGS)}, "confidence": {"type": "number"}}},
        "hair_curl": {"type": "object", "properties": {"value": {"type": "string", "enum": list(HAIR_CURL_CLASSES)}, "confidence": {"type": "number"}}},
        "hair_eumelanin_01": {"type": "object", "properties": {"value": {"type": "number"}, "confidence": {"type": "number"}}},
        "hair_pheomelanin_01": {"type": "object", "properties": {"value": {"type": "number"}, "confidence": {"type": "number"}}},
        "hair_graying_01": {"type": "object", "properties": {"value": {"type": "number"}, "confidence": {"type": "number"}}},
        "eyebrow_density_01": {"type": "object", "properties": {"value": {"type": "number"}, "confidence": {"type": "number"}}},
        "beard_grooming_01": {"type": "object", "properties": {"value": {"type": "number"}, "confidence": {"type": "number"}}},
        "body_hair_style": {"type": "object", "properties": {"value": {"type": "string", "enum": list(BODY_HAIR_STYLES)}, "confidence": {"type": "number"}}},
        "ear_flare_deg": {"type": "object", "properties": {"value": {"type": "number"}, "confidence": {"type": "number"}}},
        "nasal_hump": {"type": "object", "properties": {"value": {"type": "number"}, "confidence": {"type": "number"}}},
        "nasal_width": {"type": "object", "properties": {"value": {"type": "number"}, "confidence": {"type": "number"}}},
        "nasal_tip_rot_deg": {"type": "object", "properties": {"value": {"type": "number"}, "confidence": {"type": "number"}}},
        "body_phenotype": {"type": "object"},
        "facial_identity": {"type": "object"},
    },
}

_SEX_ALIASES = {
    "f": "female", "female": "female", "woman": "female", "adult_female": "female",
    "m": "male", "male": "male", "man": "male", "adult_male": "male",
}

_IRIS_ALIASES = {
    "blue": "Blue", "light_blue": "Blue", "grey_blue": "GreyBlue", "gray_blue": "GreyBlue",
    "grey": "GreyBlue", "gray": "GreyBlue", "blue_grey": "GreyBlue", "blue_gray": "GreyBlue",
    "green": "Green", "hazel": "Hazel", "amber": "Amber",
    "light_brown": "LightBrown", "brown": "LightBrown", "medium_brown": "LightBrown",
    "dark_brown": "DarkBrown", "black": "DarkBrown", "heterochromia": "CustomHeterochromia",
    "custom_heterochromia": "CustomHeterochromia",
}

_HAIRSTYLE_ALIASES = {
    "ponytail": "high_ponytail", "high_ponytail": "high_ponytail", "hannah": "high_ponytail",
    "waves": "shoulder_waves", "shoulder_waves": "shoulder_waves", "long_waves": "shoulder_waves",
    "bun": "low_bun", "low_bun": "low_bun", "messy_bun": "high_bun", "high_bun": "high_bun",
    "braid": "side_braid", "side_braid": "side_braid", "bob": "bob", "blonde_bob": "bob",
    "bald": "bald", "shaved": "bald", "short_crop": "short_crop", "close_crop": "close_crop",
    "buzz": "close_crop", "fade": "fade_crop", "fade_crop": "fade_crop", "side_sweep": "side_sweep",
    "wavy_espresso": "wavy_espresso", "long_wavy": "wavy_espresso", "surgeon_ponytail": "surgeon_ponytail",
    "windswept": "windswept", "brushed_back": "brushed_back", "short_wavy": "short_wavy",
    "messy_curly": "messy_curly", "trimmed_silver": "trimmed_silver", "short_receding": "short_receding",
    "receding_fringe": "receding_fringe", "auto": "auto",
}

_BODY_HAIR_ALIASES = {
    "natural": "natural_adult", "natural_adult": "natural_adult", "full": "natural_adult",
    "trimmed": "trimmed", "groomed": "trimmed", "sparse": "sparse", "light": "sparse",
    "shaved": "shaved_smooth", "smooth": "shaved_smooth", "shaved_smooth": "shaved_smooth",
}

_ANCESTRY_LOOKUP = {a.lower(): a for a in ANCESTRY_CLUSTERS}
_CURL_LOOKUP = {c.lower(): c for c in HAIR_CURL_CLASSES}


def _norm_slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")


def build_anthropometric_prompt(has_face: bool = True, has_body: bool = False) -> str:
    """Builds a clinical-anthropometric structured JSON prompt for any multimodal VLM."""
    views = []
    if has_face:
        views.append("face/head portrait")
    if has_body:
        views.append("full-body standing view")
    view_desc = " and ".join(views) if views else "supplied reference image(s)"
    return (
        "You are a clinical anthropometric & appearance estimation module for an adult-only "
        "(18-95 years) anatomical human body simulator.\n"
        f"Analyze the supplied {view_desc} and return ONLY a single valid JSON object (no prose, "
        "no markdown fences).\n"
        "Safety guardrail: estimate true apparent age objectively. Set is_adult=false if the "
        "subject appears under 18 years old.\n"
        "For every trait return {\"value\": ..., \"confidence\": <0.0..1.0>}. Lower confidence "
        "when a trait is occluded or not visible in the photo.\n"
        f"Allowed sex: {', '.join(BIOLOGICAL_SEX_VALUES)}.\n"
        f"Allowed ancestry: {', '.join(ANCESTRY_CLUSTERS)}.\n"
        f"Allowed iris_color: {', '.join(IRIS_COLOR_PRESETS)}.\n"
        f"Allowed hair_curl: {', '.join(HAIR_CURL_CLASSES)}.\n"
        f"Allowed hairstyle_slug: {', '.join(HAIRSTYLE_SLUGS)}.\n"
        f"Allowed body_hair_style: {', '.join(BODY_HAIR_STYLES)}.\n"
        "Continuous ranges: age_years [18..95], height_m [1.40..2.20], skeletal_frame_scale [0.80..1.25], "
        "body_fat_fraction [0.05..0.55], skeletal_muscle_mass_index [5.0..13.0], skin_ita_deg [-55..68], "
        "freckle_expression_01/uv_tan_01/eyebrow_scar_01/cheek_burn_scar_01/hair_graying_01/beard_grooming_01 [0..1], "
        "facial_identity axes [-1..+1] (epicanthus_fold [0..1]), body_phenotype.waist_taper_bias [-1..+1], "
        "body_phenotype.gynoid_android_bias [-1..+1], body_phenotype.gluteal_projection_scale [0.65..1.55], "
        "body_phenotype.thigh_fullness_scale [0.75..1.35], body_phenotype.breast_volume_scale [0.45..2.00]."
    )


def _strip_json_fences(raw_text: str) -> str:
    txt = raw_text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1)
    first = txt.find("{")
    last = txt.rfind("}")
    if first != -1 and last > first:
        return txt[first : last + 1]
    return txt


def _extract_val_conf(node: Any, default_conf: float = 0.70) -> Optional[tuple[Any, float]]:
    if node is None:
        return None
    if isinstance(node, dict) and "value" in node:
        conf = clamp(float(node.get("confidence", default_conf)), 0.0, 1.0)
        return node["value"], conf
    return node, default_conf


def parse_vlm_response_to_observation(
    raw_response: Dict[str, Any] | str,
    *,
    provider_tag: str = "vlm",
) -> BackendObservation:
    """Strictly parses a VLM JSON response into a `BackendObservation`.

    Enforces:
      - Hard adult-only rejection if `is_adult` is False or `age_years < 18.0` or `> 95.0`
      - Physiological range clamping for continuous estimates
      - Canonical enum normalization for discrete traits
    """
    if isinstance(raw_response, str):
        try:
            payload = json.loads(_strip_json_fences(raw_response))
        except json.JSONDecodeError as exc:
            raise ProfileValidationError(f"Invalid VLM JSON payload: {exc}") from exc
    elif isinstance(raw_response, dict):
        payload = raw_response
    else:
        raise ProfileValidationError("VLM response must be a JSON string or dict")

    if not isinstance(payload, dict):
        raise ProfileValidationError("VLM JSON root must be an object")

    obs = BackendObservation(
        backend_name="vlm",
        backend_version=PIPELINE_VERSION,
        provider_tag=provider_tag,
    )

    # 1. Hard adult-only safety guardrail
    is_adult_raw = payload.get("is_adult")
    if isinstance(is_adult_raw, dict) and "value" in is_adult_raw:
        is_adult_raw = is_adult_raw["value"]
    if is_adult_raw is False:
        raise AdultAgeInvariantError(
            "Rejected: VLM flagged is_adult=false; minor subjects are strictly forbidden."
        )
    if is_adult_raw is True:
        obs.adult_age_flag = True

    age_vc = _extract_val_conf(payload.get("age_years"), default_conf=0.75)
    if age_vc is not None:
        age_val = check_adult_age(float(age_vc[0]), "vlm.age_years")
        obs.scalars["age_years"] = ScalarEstimate(age_val, age_vc[1], "vlm", sigma=4.5)
        if obs.adult_age_flag is None:
            obs.adult_age_flag = True

    # 2. Continuous physiological fields with safe adult clamping
    scalar_specs = {
        "height_m": (1.35, 2.30, 0.06),
        "skeletal_frame_scale": (0.80, 1.25, 0.07),
        "body_fat_fraction": (0.04, 0.60, 0.055),
        "skeletal_muscle_mass_index": (4.8, 13.5, 0.9),
        "skin_ita_deg": (-55.0, 68.0, 9.0),
        "skin_eumelanin_01": (0.015, 0.45, 0.045),
        "skin_pheomelanin_01": (0.015, 0.19, 0.03),
        "freckle_expression_01": (0.0, 1.0, 0.14),
        "uv_tan_01": (0.0, 1.0, 0.18),
        "eyebrow_scar_01": (0.0, 1.0, 0.15),
        "cheek_burn_scar_01": (0.0, 1.0, 0.15),
        "hair_eumelanin_01": (0.02, 0.98, 0.12),
        "hair_pheomelanin_01": (0.0, 0.95, 0.14),
        "hair_graying_01": (0.0, 1.0, 0.12),
        "eyebrow_density_01": (0.0, 1.0, 0.15),
        "beard_grooming_01": (0.0, 1.0, 0.12),
        "ear_flare_deg": (12.0, 46.0, 5.0),
        "nasal_hump": (-1.0, 1.0, 0.25),
        "nasal_width": (-1.0, 1.0, 0.25),
        "nasal_tip_rot_deg": (-18.0, 18.0, 4.5),
    }
    for key, (lo, hi, base_sig) in scalar_specs.items():
        vc = _extract_val_conf(payload.get(key))
        if vc is not None:
            val = clamp(float(vc[0]), lo, hi)
            obs.scalars[key] = ScalarEstimate(val, vc[1], "vlm", sigma=base_sig)

    # Derive skin_eumelanin_01 if VLM gave fitzpatrick_type or skin_ita_deg but not eumelanin
    fitz_vc = _extract_val_conf(payload.get("fitzpatrick_type"))
    if fitz_vc is not None and "skin_ita_deg" not in obs.scalars:
        fitz_ita_centers = {1: 60.0, 2: 48.0, 3: 34.0, 4: 19.0, 5: -10.0, 6: -42.0}
        ft = int(clamp(round(float(fitz_vc[0])), 1, 6))
        ita = fitz_ita_centers[ft]
        obs.scalars["skin_ita_deg"] = ScalarEstimate(ita, fitz_vc[1] * 0.85, "vlm", sigma=10.0)
    if "skin_ita_deg" in obs.scalars and "skin_eumelanin_01" not in obs.scalars:
        ita_est = obs.scalars["skin_ita_deg"]
        obs.scalars["skin_eumelanin_01"] = ScalarEstimate(
            ita_deg_to_eumelanin(ita_est.value), ita_est.confidence * 0.90, "vlm", sigma=0.045
        )

    # 3. Body phenotype sub-object
    bp_node = payload.get("body_phenotype")
    if isinstance(bp_node, dict):
        bp_bounds = {
            "gynoid_android_bias": (-1.0, 1.0, 0.28),
            "waist_taper_bias": (-1.0, 1.0, 0.28),
            "gluteal_projection_scale": (0.65, 1.55, 0.16),
            "thigh_fullness_scale": (0.75, 1.35, 0.14),
            "breast_volume_scale": (0.45, 2.00, 0.22),
            "breast_ptosis_bias": (-0.50, 1.50, 0.25),
            "breast_upper_pole_bias": (-1.0, 1.0, 0.30),
        }
        for k, (lo, hi, sig) in bp_bounds.items():
            vc = _extract_val_conf(bp_node.get(k))
            if vc is not None:
                obs.scalars[f"body.{k}"] = ScalarEstimate(clamp(float(vc[0]), lo, hi), vc[1], "vlm", sigma=sig)

    # 4. Craniofacial identity sub-object
    fi_node = payload.get("facial_identity")
    if isinstance(fi_node, dict):
        for axis in FACIAL_IDENTITY_AXES:
            vc = _extract_val_conf(fi_node.get(axis))
            if vc is not None:
                lo = 0.0 if axis == "epicanthus_fold" else -1.0
                obs.scalars[f"facial.{axis}"] = ScalarEstimate(
                    clamp(float(vc[0]), lo, 1.0), vc[1], "vlm", sigma=0.35
                )

    # 5. Categorical traits with alias normalization
    def _parse_cat(
        field_name: str,
        allowed: Sequence[str],
        alias_map: Optional[Dict[str, str]] = None,
        lower_lookup: Optional[Dict[str, str]] = None,
    ) -> None:
        vc = _extract_val_conf(payload.get(field_name))
        if vc is None:
            return
        raw_s = str(vc[0]).strip()
        resolved = None
        if raw_s in allowed:
            resolved = raw_s
        elif alias_map and _norm_slug(raw_s) in alias_map:
            resolved = alias_map[_norm_slug(raw_s)]
        elif lower_lookup and raw_s.lower().replace("_", "").replace("-", "").replace(" ", "") in lower_lookup:
            resolved = lower_lookup[raw_s.lower().replace("_", "").replace("-", "").replace(" ", "")]
        if resolved is not None:
            obs.categories[field_name] = CategoryEstimate(resolved, vc[1], "vlm")
        else:
            obs.diagnostics.setdefault("ignored_enum_values", {})[field_name] = raw_s

    _parse_cat("sex", BIOLOGICAL_SEX_VALUES, alias_map=_SEX_ALIASES)
    _parse_cat("ancestry", ANCESTRY_CLUSTERS, lower_lookup=_ANCESTRY_LOOKUP)
    _parse_cat("iris_color", IRIS_COLOR_PRESETS, alias_map=_IRIS_ALIASES)
    _parse_cat("hair_curl", HAIR_CURL_CLASSES, lower_lookup=_CURL_LOOKUP)
    _parse_cat("hairstyle_slug", HAIRSTYLE_SLUGS, alias_map=_HAIRSTYLE_ALIASES)
    _parse_cat("body_hair_style", BODY_HAIR_STYLES, alias_map=_BODY_HAIR_ALIASES)

    obs.diagnostics["parsed_scalar_count"] = len(obs.scalars)
    obs.diagnostics["parsed_category_count"] = len(obs.categories)
    return obs


def _encode_image_b64(path: Path) -> tuple[str, str]:
    mime, _ = mimetypes.guess_type(str(path))
    if not mime:
        mime = "image/png"
    return mime, base64.b64encode(path.read_bytes()).decode("ascii")


def compute_vlm_cache_key(prompt: str, images: Sequence[Path], model_name: str) -> str:
    h = hashlib.sha256()
    h.update(model_name.encode("utf-8"))
    h.update(b"\x00")
    h.update(prompt.encode("utf-8"))
    for img in images:
        h.update(b"\x00")
        h.update(Path(img).read_bytes())
    return h.hexdigest()


class VLMProvider(ABC):
    """Abstract transport interface for pluggable multimodal VLM backends."""

    provider_name: str = "abstract"
    model_name: str = "unknown"

    @abstractmethod
    def query(
        self,
        prompt: str,
        images: Sequence[Path],
        json_schema: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Executes a multimodal structured-JSON query and returns a parsed dict."""


class OfflineMockVLMProvider(VLMProvider):
    """Deterministic zero-network VLM mock for offline testing, demos, and CI."""

    provider_name = "offline_mock"

    def __init__(
        self,
        canned_response: Optional[Dict[str, Any]] = None,
        model_name: str = "mock-anthropometry-v1",
    ) -> None:
        self.model_name = model_name
        self._canned = canned_response or {
            "is_adult": True,
            "age_years": {"value": 24.0, "confidence": 0.84},
            "sex": {"value": "female", "confidence": 0.94},
            "ancestry": {"value": "NorthernNortheasternEuropean", "confidence": 0.78},
            "height_m": {"value": 1.70, "confidence": 0.62},
            "iris_color": {"value": "Blue", "confidence": 0.80},
            "hairstyle_slug": {"value": "high_ponytail", "confidence": 0.88},
            "hair_curl": {"value": "Type1B", "confidence": 0.82},
            "body_hair_style": {"value": "natural_adult", "confidence": 0.45},
            "freckle_expression_01": {"value": 0.28, "confidence": 0.76},
        }

    def query(self, prompt: str, images: Sequence[Path], json_schema: Dict[str, Any]) -> Dict[str, Any]:
        return json.loads(json.dumps(self._canned))


class CachedReplayVLMProvider(VLMProvider):
    """Deterministic JSON cache / replay transport (`--vlm-json`).

    If `fallback_provider` is given and the cache file does not exist yet, queries the
    live provider and persists the response with its SHA-256 request key.
    """

    provider_name = "cached_replay"

    def __init__(
        self,
        cache_path: Path,
        fallback_provider: Optional[VLMProvider] = None,
    ) -> None:
        self.cache_path = Path(cache_path)
        self.fallback_provider = fallback_provider
        self.model_name = (
            f"replay({fallback_provider.model_name})" if fallback_provider else f"replay:{self.cache_path.name}"
        )

    def query(self, prompt: str, images: Sequence[Path], json_schema: Dict[str, Any]) -> Dict[str, Any]:
        if self.cache_path.is_file():
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "response" in data and isinstance(data["response"], dict):
                return data["response"]
            if isinstance(data, dict):
                return data
            raise ProfileValidationError(f"Cached VLM file {self.cache_path} must contain a JSON object")

        if self.fallback_provider is None:
            raise FileNotFoundError(f"Cached VLM JSON file not found: {self.cache_path}")

        resp = self.fallback_provider.query(prompt, images, json_schema)
        envelope = {
            "provider": self.fallback_provider.provider_name,
            "model": self.fallback_provider.model_name,
            "cache_key_sha256": compute_vlm_cache_key(prompt, images, self.fallback_provider.model_name),
            "response": resp,
        }
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(envelope, indent=2, ensure_ascii=True), encoding="utf-8")
        return resp


class GeminiVLMProvider(VLMProvider):
    """Google Gemini REST API transport via Python stdlib `urllib` (reads `GEMINI_API_KEY`)."""

    provider_name = "gemini"

    def __init__(
        self,
        model_name: str = "gemini-2.5-flash",
        api_key_env: str = "GEMINI_API_KEY",
        timeout_s: float = 45.0,
        endpoint_base: str = "https://generativelanguage.googleapis.com/v1beta/models",
    ) -> None:
        self.model_name = model_name
        self.api_key_env = api_key_env
        self.timeout_s = float(timeout_s)
        self.endpoint_base = endpoint_base.rstrip("/")

    def query(self, prompt: str, images: Sequence[Path], json_schema: Dict[str, Any]) -> Dict[str, Any]:
        api_key = os.environ.get(self.api_key_env, "").strip()
        if not api_key:
            raise RuntimeError(
                f"GeminiVLMProvider requires environment variable {self.api_key_env} to be set."
            )
        parts: List[Dict[str, Any]] = [{"text": prompt}]
        for img in images:
            mime, b64 = _encode_image_b64(Path(img))
            parts.append({"inline_data": {"mime_type": mime, "data": b64}})

        body = {
            "contents": [{"parts": parts}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }
        url = f"{self.endpoint_base}/{self.model_name}:generateContent"
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        text = raw["candidates"][0]["content"]["parts"][0]["text"]
        return json.loads(_strip_json_fences(text))


class OpenAICompatVLMProvider(VLMProvider):
    """OpenAI-compatible `/v1/chat/completions` transport (OpenAI, Ollama, vLLM, llama.cpp)."""

    provider_name = "openai_compat"

    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        require_api_key: bool = False,
        timeout_s: float = 60.0,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.require_api_key = require_api_key
        self.timeout_s = float(timeout_s)

    def query(self, prompt: str, images: Sequence[Path], json_schema: Dict[str, Any]) -> Dict[str, Any]:
        api_key = os.environ.get(self.api_key_env, "").strip()
        if self.require_api_key and not api_key:
            raise RuntimeError(
                f"OpenAICompatVLMProvider requires environment variable {self.api_key_env} to be set."
            )
        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        for img in images:
            mime, b64 = _encode_image_b64(Path(img))
            content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})

        body = {
            "model": self.model_name,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": content}],
        }
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        text = raw["choices"][0]["message"]["content"]
        return json.loads(_strip_json_fences(text))


def analyze_photos_vlm(
    provider: VLMProvider,
    *,
    face_image: Optional[Path] = None,
    body_image: Optional[Path] = None,
) -> BackendObservation:
    """Runs the pluggable VLM backend and returns a validated `BackendObservation`."""
    images: List[Path] = []
    if face_image is not None:
        images.append(Path(face_image))
    if body_image is not None:
        images.append(Path(body_image))
    prompt = build_anthropometric_prompt(has_face=face_image is not None, has_body=body_image is not None)
    raw = provider.query(prompt, images, VLM_OUTPUT_JSON_SCHEMA)
    return parse_vlm_response_to_observation(
        raw,
        provider_tag=f"{provider.provider_name}:{provider.model_name}",
    )
