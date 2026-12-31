#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CLI entry point for the Body Simulator Photo-to-Model Multi-Backend Pipeline.

Unites up to three complementary estimation backends:
  1. Pure algorithmic CV (`--face`, `--body`)
  2. Pluggable VLM semantic extractor (`--vlm-json` or `--vlm-provider gemini|openai|mock|none`)
  3. 3D mesh canonical fitter & C2 Wendland RBF solver (`--head-obj`, `--body-obj`)

Emits:
  - Strict JSON `CharacterFitProfile` (`--out`) including mapped `BodyGenome`, `HumanGenotype`,
    `AppearanceControlsSpec`, and compact C2 Wendland RBF surface residual tables
  - Ready-to-run `bs_studio_render` CLI flags (`--out-cli` and printed to stdout)
  - Optional C++26 preset stub header (`--out-cpp`)

Example:
  python3 -m tools.photo_to_model.pipeline \\
    --face portrait.png --body full_body.png \\
    --head-obj head.obj --body-obj body.obj \\
    --vlm-json cached_vlm.json \\
    --out /tmp/character_fit_profile.json
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import sys
from typing import List, Optional, Sequence, Tuple

from .backends.algorithmic_cv import analyze_photos_cv
from .backends.mesh3d_fitter import analyze_meshes_3d
from .backends.vlm_adapter import (
    CachedReplayVLMProvider,
    GeminiVLMProvider,
    OfflineMockVLMProvider,
    OpenAICompatVLMProvider,
    VLMProvider,
    analyze_photos_vlm,
)
from .fusion import fuse_observations
from .schema import BackendObservation, CharacterFitProfile


def _parse_eyes_arg(spec: Optional[str]) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    if not spec:
        return None
    parts = [float(x.strip()) for x in spec.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("--face-eyes expects x1,y1,x2,y2 pixel coordinates")
    return ((parts[0], parts[1]), (parts[2], parts[3]))


def _build_vlm_provider(
    provider_kind: str,
    vlm_json: Optional[Path],
    vlm_model: Optional[str],
    vlm_base_url: Optional[str],
) -> Optional[VLMProvider]:
    kind = (provider_kind or "none").strip().lower()
    live: Optional[VLMProvider] = None
    if kind == "mock":
        live = OfflineMockVLMProvider(model_name=vlm_model or "mock-anthropometry-v1")
    elif kind == "gemini":
        live = GeminiVLMProvider(model_name=vlm_model or "gemini-2.5-flash")
    elif kind == "openai":
        live = OpenAICompatVLMProvider(
            model_name=vlm_model or "gpt-4o-mini",
            base_url=vlm_base_url or "https://api.openai.com/v1",
        )
    elif kind != "none":
        raise ValueError(f"Unsupported --vlm-provider {provider_kind!r} (use none|mock|gemini|openai)")

    if vlm_json is not None:
        return CachedReplayVLMProvider(Path(vlm_json), fallback_provider=live)
    return live


def run_pipeline(
    *,
    face_image: Optional[Path] = None,
    body_image: Optional[Path] = None,
    face_eyes_px: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None,
    head_mesh: Optional[Path] = None,
    body_mesh: Optional[Path] = None,
    vlm_provider: Optional[VLMProvider] = None,
    profile_id: str = "fitted_adult_01",
    display_label: str = "Fitted Adult Profile",
    explicit_age_years: Optional[float] = None,
    explicit_sex: Optional[str] = None,
    target_height_m: Optional[float] = None,
    solve_rbf: bool = True,
) -> CharacterFitProfile:
    """Executes all configured backends and returns the fused, validated `CharacterFitProfile`."""
    observations: List[BackendObservation] = []

    if face_image is not None or body_image is not None:
        observations.append(
            analyze_photos_cv(
                face_image=Path(face_image) if face_image else None,
                body_image=Path(body_image) if body_image else None,
                face_eyes_px=face_eyes_px,
            )
        )

    vlm_sex_hint = explicit_sex
    if vlm_provider is not None:
        vlm_obs = analyze_photos_vlm(
            vlm_provider,
            face_image=Path(face_image) if face_image else None,
            body_image=Path(body_image) if body_image else None,
        )
        observations.append(vlm_obs)
        if vlm_sex_hint is None and "sex" in vlm_obs.categories:
            vlm_sex_hint = vlm_obs.categories["sex"].value

    if head_mesh is not None or body_mesh is not None:
        observations.append(
            analyze_meshes_3d(
                head_mesh=Path(head_mesh) if head_mesh else None,
                body_mesh=Path(body_mesh) if body_mesh else None,
                target_height_m=target_height_m,
                sex_hint=vlm_sex_hint or "female",
                solve_rbf=solve_rbf,
            )
        )

    if not observations:
        raise ValueError(
            "No inputs provided: specify at least one of --face, --body, --head-obj, --body-obj, or --vlm-json/--vlm-provider."
        )

    return fuse_observations(
        observations,
        profile_id=profile_id,
        display_label=display_label,
        explicit_age_years=explicit_age_years,
        explicit_sex=explicit_sex,
        explicit_height_m=target_height_m,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Body Simulator Photo-to-Model Multi-Backend Character Fitter (strictly adults 18-95y)."
    )
    ap.add_argument("--face", type=Path, default=None, help="Path to front face/head portrait image")
    ap.add_argument("--face-eyes", type=str, default=None, help="Optional pupil pixels x1,y1,x2,y2")
    ap.add_argument("--body", type=Path, default=None, help="Path to standing full-body photo")
    ap.add_argument("--head-obj", type=Path, default=None, help="Path to 3D head mesh (.obj, .ply, or .glb)")
    ap.add_argument("--body-obj", type=Path, default=None, help="Path to 3D full-body mesh (.obj, .ply, or .glb)")
    ap.add_argument("--vlm-json", type=Path, default=None, help="Cached VLM JSON response (or cache target)")
    ap.add_argument(
        "--vlm-provider",
        choices=("none", "mock", "gemini", "openai"),
        default="none",
        help="Optional VLM transport provider (default: none)",
    )
    ap.add_argument("--vlm-model", type=str, default=None, help="Override VLM model name")
    ap.add_argument("--vlm-base-url", type=str, default=None, help="Override base URL for OpenAI-compatible VLM")
    ap.add_argument("--profile-id", type=str, default="fitted_adult_01", help="Profile identifier slug")
    ap.add_argument("--display-label", type=str, default="Fitted Adult Profile", help="Human-readable ASCII label")
    ap.add_argument("--age", type=float, default=None, help="Explicit adult age in years [18.0..95.0]")
    ap.add_argument("--sex", choices=("male", "female"), default=None, help="Explicit biological sex override")
    ap.add_argument("--target-height-m", type=float, default=None, help="Explicit stature anchor in meters")
    ap.add_argument("--skip-rbf", action="store_true", help="Skip compact C2 Wendland RBF surface residual solve")
    ap.add_argument("--out", type=Path, required=True, help="Output CharacterFitProfile JSON path")
    ap.add_argument("--out-cpp", type=Path, default=None, help="Optional output C++26 preset stub header path")
    ap.add_argument("--out-cli", type=Path, default=None, help="Optional output bs_studio_render CLI command file")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    vlm_provider = _build_vlm_provider(args.vlm_provider, args.vlm_json, args.vlm_model, args.vlm_base_url)
    profile = run_pipeline(
        face_image=args.face,
        body_image=args.body,
        face_eyes_px=_parse_eyes_arg(args.face_eyes),
        head_mesh=args.head_obj,
        body_mesh=args.body_obj,
        vlm_provider=vlm_provider,
        profile_id=args.profile_id,
        display_label=args.display_label,
        explicit_age_years=args.age,
        explicit_sex=args.sex,
        target_height_m=args.target_height_m,
        solve_rbf=not args.skip_rbf,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(profile.to_json(indent=2) + "\n", encoding="utf-8")

    cli_args = profile.to_studio_render_cli_args(out_png=f"{profile.profile_id}_preview.png")
    cli_cmd = "./bs_studio_render " + " ".join(shlex.quote(a) for a in cli_args)

    if args.out_cli is not None:
        args.out_cli.parent.mkdir(parents=True, exist_ok=True)
        args.out_cli.write_text(cli_cmd + "\n", encoding="utf-8")

    if args.out_cpp is not None:
        args.out_cpp.parent.mkdir(parents=True, exist_ok=True)
        args.out_cpp.write_text(profile.to_cpp_preset_stub(), encoding="utf-8")

    print(f"=== Body Simulator Photo-to-Model Fit: {profile.profile_id} ===")
    print(f"Active backends : {', '.join(profile.provenance.active_backends)}")
    print(
        f"Demographics    : age={profile.age_years:.1f}y | sex={profile.sex} | "
        f"height={profile.height_m:.3f}m | ancestry={profile.ancestry}"
    )
    print(
        f"Skin & Iris     : ITA={profile.appearance.skin_ita_deg:+.1f} deg (Fitzpatrick {profile.appearance.fitzpatrick_type}) | "
        f"eum={profile.appearance.skin_eumelanin_01:.3f} | freckles={profile.appearance.freckle_expression_01:.2f} | "
        f"iris={profile.appearance.iris_color}"
    )
    print(
        f"Hair & Body     : style={profile.appearance.hairstyle_slug} ({profile.appearance.hair_curl}) | "
        f"frame={profile.skeletal_frame_scale:.3f} | bf={profile.body_fat_fraction:.3f} | "
        f"smmi={profile.skeletal_muscle_mass_index:.2f} | waist_taper={profile.phenotype.waist_taper_bias:+.2f} | "
        f"gynoid={profile.phenotype.gynoid_android_bias:+.2f}"
    )
    print(
        f"C2 RBF Fields   : head={'ON' if profile.head_surface_rbf.enabled else 'OFF'} "
        f"({len(profile.head_surface_rbf.anchors)} anchors, rms={profile.head_surface_rbf.rms_fit_error_mm:.2f} mm) | "
        f"body={'ON' if profile.body_surface_rbf.enabled else 'OFF'} "
        f"({len(profile.body_surface_rbf.anchors)} anchors, rms={profile.body_surface_rbf.rms_fit_error_mm:.2f} mm)"
    )
    print(
        f"Confidence      : overall={profile.confidence.overall:.2f} | demo={profile.confidence.demographics:.2f} | "
        f"skin={profile.confidence.skin_chromophores:.2f} | iris={profile.confidence.iris_appearance:.2f} | "
        f"face={profile.confidence.craniofacial_geometry:.2f} | body={profile.confidence.body_anthropometry:.2f} | "
        f"conflicts={profile.provenance.fusion_conflict_count}"
    )
    print(f"Wrote profile   : {args.out}")
    print(f"Studio CLI      : {cli_cmd}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
