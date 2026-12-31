#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Comprehensive offline automated test suite for `tools/photo_to_model`.

Verifies all three backends, Bayesian fusion, strict adult-only (18-95y) guardrails,
schema serialization, C++ preset export, Umeyama alignment, Wendland-C2 RBF solving,
and full CLI pipeline execution using deterministic synthetic assets (zero network calls).

Run:
  python3 tools/photo_to_model/test_pipeline.py
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

# Ensure repo root is importable when invoked directly as `python3 tools/photo_to_model/test_pipeline.py`
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.photo_to_model.backends.algorithmic_cv import analyze_photos_cv
from tools.photo_to_model.backends.mesh3d_fitter import (
    analyze_meshes_3d,
    load_mesh_file,
    solve_wendland_c2_rbf,
    umeyama_similarity_alignment,
)
from tools.photo_to_model.backends.vlm_adapter import (
    CachedReplayVLMProvider,
    GeminiVLMProvider,
    OfflineMockVLMProvider,
    analyze_photos_vlm,
    parse_vlm_response_to_observation,
)
from tools.photo_to_model.fusion import fuse_observations
from tools.photo_to_model.pipeline import main as pipeline_main, run_pipeline
from tools.photo_to_model.schema import (
    AdultAgeInvariantError,
    BackendObservation,
    CategoryEstimate,
    CharacterFitProfile,
    ProfileValidationError,
    RbfControlPointDelta,
    ScalarEstimate,
    SurfaceResidualField,
)


# ---------------------------------------------------------------------------
# Deterministic Synthetic Test Asset Generators
# ---------------------------------------------------------------------------
def make_synthetic_face_image(
    out_path: Path,
    *,
    skin_rgb: tuple[int, int, int] = (232, 192, 166),
    iris_rgb: tuple[int, int, int] = (72, 132, 188),
    hair_root_rgb: tuple[int, int, int] = (145, 118, 76),
    hair_tip_rgb: tuple[int, int, int] = (198, 168, 114),
    lip_rgb: tuple[int, int, int] = (192, 112, 110),
    add_freckles: bool = False,
    color_cast: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Path:
    """Renders a clean 320x380 synthetic adult portrait with known skin, iris, hair, and freckles."""
    w, h = 320, 380
    img = Image.new("RGB", (w, h), (222, 224, 226))
    dr = ImageDraw.Draw(img)

    # Hair crown (root) & lateral strands (tips)
    dr.ellipse([54, 18, 266, 220], fill=hair_root_rgb)
    dr.rectangle([42, 140, 108, 355], fill=hair_tip_rgb)
    dr.rectangle([212, 140, 278, 355], fill=hair_tip_rgb)

    # Neck & facial oval
    dr.rectangle([130, 278, 190, 365], fill=skin_rgb)
    dr.ellipse([82, 74, 238, 296], fill=skin_rgb)

    # Optional malar/nasal freckles
    if add_freckles:
        rng = np.random.default_rng(42)
        f_col = (
            max(0, skin_rgb[0] - 42),
            max(0, skin_rgb[1] - 48),
            max(0, skin_rgb[2] - 54),
        )
        for _ in range(95):
            fx = int(rng.integers(106, 214))
            fy = int(rng.integers(178, 224))
            dr.ellipse([fx - 1, fy - 1, fx + 1, fy + 1], fill=f_col)

    # Bilateral eyes: sclera -> iris ring -> dark pupil
    for ex in (128, 192):
        ey = 166
        dr.ellipse([ex - 16, ey - 8, ex + 16, ey + 8], fill=(242, 240, 238))
        dr.ellipse([ex - 7, ey - 7, ex + 7, ey + 7], fill=iris_rgb)
        dr.ellipse([ex - 2, ey - 2, ex + 2, ey + 2], fill=(18, 18, 20))

    # Lips
    dr.ellipse([134, 236, 186, 254], fill=lip_rgb)

    if color_cast != (1.0, 1.0, 1.0):
        arr = np.asarray(img, dtype=np.float64)
        arr[..., 0] *= color_cast[0]
        arr[..., 1] *= color_cast[1]
        arr[..., 2] *= color_cast[2]
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    img.save(out_path)
    return out_path


def make_synthetic_body_image(
    out_path: Path,
    *,
    shoulder_hw: int = 58,
    waist_hw: int = 30,
    hip_hw: int = 50,
    thigh_hw: int = 22,
) -> Path:
    """Renders a clean 300x520 standing A-pose silhouette with controlled shoulder/waist/hip widths."""
    w, h = 300, 520
    img = Image.new("RGB", (w, h), (235, 236, 238))
    dr = ImageDraw.Draw(img)
    cx = w // 2
    y_top, y_bot = 20, 500
    bh = y_bot - y_top
    body_col = (196, 162, 144)

    # Head + neck
    dr.ellipse([cx - 22, y_top, cx + 22, y_top + 60], fill=body_col)
    dr.rectangle([cx - 12, y_top + 56, cx + 12, y_top + 82], fill=body_col)

    # Torso polygon (shoulders -> bust -> waist -> hip -> pelvis)
    pts_left = [
        (cx - shoulder_hw, y_top + int(0.18 * bh)),
        (cx - int(0.86 * shoulder_hw), y_top + int(0.27 * bh)),
        (cx - waist_hw, y_top + int(0.37 * bh)),
        (cx - hip_hw, y_top + int(0.48 * bh)),
        (cx - int(0.92 * hip_hw), y_top + int(0.53 * bh)),
    ]
    pts_right = [(2 * cx - x, y) for (x, y) in reversed(pts_left)]
    dr.polygon(pts_left + pts_right, fill=body_col)

    # Hanging A-pose arms separated by clean air gap
    for sgn in (-1, 1):
        ax0 = cx + sgn * (shoulder_hw - 6)
        ax1 = cx + sgn * (shoulder_hw + 18)
        dr.line([(ax0, y_top + int(0.20 * bh)), (ax1, y_top + int(0.54 * bh))], fill=body_col, width=16)

    # Two separated legs from crotch (~0.53 from top -> 0.47 leg ratio) down to soles
    crotch_y = y_top + int(0.53 * bh)
    for sgn in (-1, 1):
        lx_top = cx + sgn * int(0.50 * hip_hw)
        lx_bot = cx + sgn * 22
        dr.polygon(
            [
                (lx_top - thigh_hw // 2, crotch_y),
                (lx_top + thigh_hw // 2, crotch_y),
                (lx_bot + 10, y_bot),
                (lx_bot - 10, y_bot),
            ],
            fill=body_col,
        )

    img.save(out_path)
    return out_path


def make_synthetic_head_obj(
    out_path: Path,
    *,
    bizyg_half_m: float = 0.072,
    jaw_ratio: float = 0.74,
    nose_proj_m: float = 0.022,
    as_ply: bool = False,
) -> Path:
    """Generates a deterministic synthetic 3D head mesh in canonical coordinates (meters)."""
    verts = []
    dys = np.linspace(-0.095, 0.115, 34)
    ths = np.linspace(-math.pi, math.pi, 48, endpoint=False)
    for dy in dys:
        t_crown = max(0.0, (-dy - 0.045) / 0.060)
        t_jaw = max(0.0, (dy - 0.025) / 0.090)
        rx = bizyg_half_m * max(0.28, 1.0 - 0.42 * (t_crown ** 1.7)) * (1.0 - (1.0 - jaw_ratio) * min(1.0, t_jaw))
        rz = 0.098 * max(0.28, 1.0 - 0.40 * (t_crown ** 1.7)) * (1.0 - 0.14 * min(1.0, t_jaw))
        for th in ths:
            abs_th = abs(th)
            # Nasion dip at dy=0, nose tip peak at dy=+0.036, chin peak at dy=+0.098
            nose = nose_proj_m * math.exp(-((dy - 0.036) / 0.015) ** 2) * math.exp(-((abs_th) / 0.16) ** 2)
            nasion = -0.004 * math.exp(-((dy - 0.002) / 0.010) ** 2) * math.exp(-((abs_th) / 0.18) ** 2)
            chin = 0.009 * math.exp(-((dy - 0.098) / 0.014) ** 2) * math.exp(-((abs_th) / 0.25) ** 2)
            x = rx * math.sin(th)
            z = rz * math.cos(th) + (nose + nasion + chin) * max(0.0, math.cos(th))
            y = -dy
            verts.append((x, y, z))

    if as_ply:
        lines = [
            "ply",
            "format ascii 1.0",
            f"element vertex {len(verts)}",
            "property float x",
            "property float y",
            "property float z",
            "end_header",
        ]
        lines += [f"{x:.6f} {y:.6f} {z:.6f}" for (x, y, z) in verts]
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for (x, y, z) in verts]
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def make_synthetic_body_obj(
    out_path: Path,
    *,
    height_m: float = 1.70,
    waist_rx: float = 0.105,
    waist_rz: float = 0.088,
    hip_rx: float = 0.172,
    hip_rz: float = 0.118,
    shoulder_rx: float = 0.195,
) -> Path:
    """Generates a deterministic synthetic 3D standing human body mesh with arms and legs."""
    st = height_m / 1.74
    verts = []

    # Feet (protruding forward +Z so anterior detection works deterministically)
    for sgn in (-1.0, 1.0):
        for z in np.linspace(-0.04, 0.18, 12):
            for th in np.linspace(0, 2 * math.pi, 10, endpoint=False):
                verts.append((sgn * 0.085 * st + 0.035 * math.cos(th), 0.02 + 0.015 * math.sin(th), z * st))

    # Legs (yn 0.05..0.80)
    for yn in np.linspace(0.05, 0.80, 24):
        r_leg = (0.048 + 0.038 * ((yn - 0.05) / 0.75)) * st
        for sgn in (-1.0, 1.0):
            xc = sgn * (0.085 + 0.010 * (yn / 0.80)) * st
            for th in np.linspace(0, 2 * math.pi, 20, endpoint=False):
                verts.append((xc + r_leg * math.cos(th), yn * st, r_leg * math.sin(th)))

    # Trunk (yn 0.82..1.48)
    ys_prof = np.array([0.82, 0.90, 0.98, 1.07, 1.18, 1.26, 1.38, 1.44, 1.48])
    rxs_prof = np.array([hip_rx * 0.94, hip_rx, hip_rx * 0.84, waist_rx, 0.132, 0.148, shoulder_rx * 0.90, shoulder_rx, 0.056])
    rzs_prof = np.array([hip_rz * 0.92, hip_rz, 0.102, waist_rz, 0.102, 0.122, 0.100, 0.092, 0.054])
    for yn in np.linspace(0.82, 1.48, 32):
        rx = float(np.interp(yn, ys_prof, rxs_prof)) * st
        rz = float(np.interp(yn, ys_prof, rzs_prof)) * st
        for th in np.linspace(0, 2 * math.pi, 36, endpoint=False):
            verts.append((rx * math.cos(th), yn * st, rz * math.sin(th)))

    # Hanging arms separated from torso by clear air gap
    for yn in np.linspace(0.75, 1.34, 18):
        for sgn in (-1.0, 1.0):
            xc = sgn * (0.215 + 0.040 * (1.34 - yn)) * st
            r_arm = 0.036 * st
            for th in np.linspace(0, 2 * math.pi, 14, endpoint=False):
                verts.append((xc + r_arm * math.cos(th), yn * st, -0.02 * st + r_arm * math.sin(th)))

    # Head crown up to height_m
    for yn in np.linspace(1.50, 1.74, 10):
        t = abs((yn - 1.62) / 0.12)
        r_hd = 0.078 * max(0.2, math.sqrt(max(0.0, 1.0 - t * t))) * st
        for th in np.linspace(0, 2 * math.pi, 18, endpoint=False):
            verts.append((r_hd * math.cos(th), yn * st, r_hd * math.sin(th)))

    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for (x, y, z) in verts]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# Unit & Integration Tests
# ---------------------------------------------------------------------------
class TestSchemaAndGuardrails(unittest.TestCase):
    def test_adult_age_bounds_strict(self) -> None:
        for valid_age in (18.0, 23.0, 64.5, 95.0):
            p = CharacterFitProfile(age_years=valid_age)
            p.validate()

        for bad_age in (17.99, 12.0, 0.0, -5.0, 95.1, 120.0, float("nan"), float("inf")):
            with self.assertRaises(AdultAgeInvariantError):
                CharacterFitProfile(age_years=bad_age).validate()

    def test_json_roundtrip_and_exports(self) -> None:
        p = CharacterFitProfile(
            profile_id="test_adult_f24",
            display_label="Test Adult Female",
            age_years=24.0,
            height_m=1.69,
            sex="female",
        )
        raw_json = p.to_json()
        p2 = CharacterFitProfile.from_json(raw_json)
        self.assertAlmostEqual(p2.age_years, 24.0)
        self.assertAlmostEqual(p2.height_m, 1.69)

        genome = p2.to_body_genome_dict()
        self.assertEqual(genome["sex"], "BiologicalSex::Female")
        genotype = p2.to_human_genotype_dict()
        self.assertEqual(genotype["preset_id"], "test_adult_f24")
        app_map = p2.to_appearance_controls_dict()
        self.assertIn("appearance_controls_spec", app_map)
        self.assertIn("scalp_hair", app_map["appearance_controls_spec"])
        self.assertIn("face_micro", app_map["appearance_controls_spec"])
        cli = p2.to_studio_render_cli_args()
        self.assertIn("--age", cli)
        self.assertIn("--melanin", cli)
        self.assertIn("--waist-taper", cli)
        stub = p2.to_cpp_preset_stub()
        self.assertIn("make_fitted_profile_test_adult_f24", stub)
        self.assertIn('#include "core/character_fit_profile.h"', stub)

    def test_invalid_snp_rejected(self) -> None:
        p = CharacterFitProfile()
        p.estimated_snps.rs12913832_herc2_g = 3
        with self.assertRaises(ProfileValidationError):
            p.validate()


class TestAlgorithmicCVBackend(unittest.TestCase):
    def test_fair_blue_eyed_freckled_face(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            img_p = make_synthetic_face_image(
                Path(td) / "fair_face.png",
                skin_rgb=(234, 196, 172),
                iris_rgb=(66, 134, 196),
                hair_root_rgb=(135, 110, 70),
                hair_tip_rgb=(202, 174, 118),
                add_freckles=True,
            )
            obs = analyze_photos_cv(face_image=img_p)
            self.assertEqual(obs.backend_name, "algorithmic_cv")
            self.assertGreater(obs.scalars["skin_ita_deg"].value, 38.0)
            self.assertIn(obs.categories["iris_color"].value, ("Blue", "GreyBlue"))
            self.assertGreater(obs.scalars["hair_root_to_tip_lightness_delta"].value, 5.0)
            self.assertGreater(obs.scalars["freckle_expression_01"].value, 0.08)

    def test_deep_fitzpatrick_dark_eyed_face(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            img_p = make_synthetic_face_image(
                Path(td) / "deep_face.png",
                skin_rgb=(88, 56, 40),
                iris_rgb=(42, 28, 18),
                hair_root_rgb=(22, 20, 20),
                hair_tip_rgb=(24, 22, 22),
            )
            obs = analyze_photos_cv(face_image=img_p)
            self.assertLess(obs.scalars["skin_ita_deg"].value, 10.0)
            self.assertGreater(obs.scalars["skin_eumelanin_01"].value, 0.22)
            self.assertEqual(obs.categories["iris_color"].value, "DarkBrown")

    def test_color_constancy_mitigates_warm_cast(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clean_p = make_synthetic_face_image(Path(td) / "clean.png")
            warm_p = make_synthetic_face_image(Path(td) / "warm.png", color_cast=(1.16, 1.00, 0.80))
            o_clean = analyze_photos_cv(face_image=clean_p)
            o_warm = analyze_photos_cv(face_image=warm_p)
            self.assertLess(abs(o_clean.scalars["skin_ita_deg"].value - o_warm.scalars["skin_ita_deg"].value), 10.0)

    def test_body_silhouette_hourglass_vs_android(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gyn_p = make_synthetic_body_image(Path(td) / "gyn.png", shoulder_hw=50, waist_hw=26, hip_hw=52)
            and_p = make_synthetic_body_image(Path(td) / "and.png", shoulder_hw=68, waist_hw=44, hip_hw=46)
            o_gyn = analyze_photos_cv(body_image=gyn_p)
            o_and = analyze_photos_cv(body_image=and_p)
            self.assertGreater(o_gyn.scalars["body.waist_taper_bias"].value, o_and.scalars["body.waist_taper_bias"].value)
            self.assertLess(o_gyn.scalars["body.gynoid_android_bias"].value, o_and.scalars["body.gynoid_android_bias"].value)
            self.assertGreater(o_and.scalars["skeletal_frame_scale"].value, o_gyn.scalars["skeletal_frame_scale"].value)


class TestVLMAdapterBackend(unittest.TestCase):
    def test_minor_rejection_guardrail(self) -> None:
        with self.assertRaises(AdultAgeInvariantError):
            parse_vlm_response_to_observation({"is_adult": False, "age_years": {"value": 20, "confidence": 0.8}})
        with self.assertRaises(AdultAgeInvariantError):
            parse_vlm_response_to_observation({"is_adult": True, "age_years": {"value": 15.5, "confidence": 0.9}})

    def test_fenced_json_alias_and_clamping(self) -> None:
        raw = """```json
        {
          "is_adult": true,
          "age_years": {"value": 27, "confidence": 0.88},
          "sex": {"value": "Woman", "confidence": 0.95},
          "iris_color": {"value": "grey-blue", "confidence": 0.82},
          "hairstyle_slug": {"value": "ponytail", "confidence": 0.90},
          "hair_curl": {"value": "type2b", "confidence": 0.80},
          "body_fat_fraction": {"value": 0.95, "confidence": 0.5}
        }
        ```"""
        obs = parse_vlm_response_to_observation(raw)
        self.assertEqual(obs.categories["sex"].value, "female")
        self.assertEqual(obs.categories["iris_color"].value, "GreyBlue")
        self.assertEqual(obs.categories["hairstyle_slug"].value, "high_ponytail")
        self.assertEqual(obs.categories["hair_curl"].value, "Type2B")
        self.assertLessEqual(obs.scalars["body_fat_fraction"].value, 0.60)

    def test_cached_replay_and_missing_gemini_key(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache_p = Path(td) / "vlm_cache.json"
            mock = OfflineMockVLMProvider()
            replay = CachedReplayVLMProvider(cache_p, fallback_provider=mock)
            obs1 = analyze_photos_vlm(replay)
            self.assertTrue(cache_p.is_file())
            replay_only = CachedReplayVLMProvider(cache_p)
            obs2 = analyze_photos_vlm(replay_only)
            self.assertEqual(obs1.scalars["age_years"].value, obs2.scalars["age_years"].value)

        prev = os.environ.pop("GEMINI_API_KEY", None)
        try:
            with self.assertRaises(RuntimeError):
                GeminiVLMProvider().query("test", [], {})
        finally:
            if prev is not None:
                os.environ["GEMINI_API_KEY"] = prev


class TestMesh3DFitterBackend(unittest.TestCase):
    def test_umeyama_exact_recovery(self) -> None:
        rng = np.random.default_rng(7)
        src = rng.normal(size=(24, 3))
        ang = 0.65
        rot_true = np.array(
            [
                [math.cos(ang), -math.sin(ang), 0.0],
                [math.sin(ang), math.cos(ang), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        s_true = 1.42
        t_true = np.array([0.15, -0.32, 0.08])
        dst = s_true * (src @ rot_true.T) + t_true
        s_est, r_est, t_est, rmse = umeyama_similarity_alignment(src, dst, with_scale=True)
        self.assertLess(rmse, 1e-10)
        self.assertAlmostEqual(s_est, s_true, places=6)
        self.assertTrue(np.allclose(r_est, rot_true, atol=1e-6))
        self.assertTrue(np.allclose(t_est, t_true, atol=1e-6))

    def test_wendland_c2_rbf_solver_and_support_compactness(self) -> None:
        rng = np.random.default_rng(12)
        pts = np.zeros((60, 4), dtype=np.float64)
        pts[:, :3] = rng.uniform(-0.10, 0.10, size=(60, 3))
        # Smooth symmetric displacement field
        deltas = np.zeros((60, 3), dtype=np.float64)
        deltas[:, 0] = 0.012 * np.sin(8.0 * pts[:, 0])
        deltas[:, 2] = 0.010 * np.cos(7.0 * pts[:, 1])
        field, stats = solve_wendland_c2_rbf(
            pts, deltas, num_anchors=28, support_radius_m=0.09, ridge_lambda=0.005, bilateral_symmetric=True
        )
        self.assertTrue(field.enabled)
        self.assertLess(stats["rms_after_mm"], stats["rms_before_mm"] * 0.45)
        # Compact support guarantee: far point evaluates to exact zero
        far_delta = field.evaluate_wendland_c2(np.array([5.0, 5.0, 5.0]))
        self.assertTrue(np.allclose(far_delta, 0.0))

    def test_head_obj_ply_and_body_obj_fitting(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            head_obj = make_synthetic_head_obj(Path(td) / "head.obj", bizyg_half_m=0.070, jaw_ratio=0.72)
            head_ply = make_synthetic_head_obj(Path(td) / "head.ply", bizyg_half_m=0.070, jaw_ratio=0.72, as_ply=True)
            body_obj = make_synthetic_body_obj(Path(td) / "body.obj", height_m=1.69, waist_rx=0.102, hip_rx=0.172)

            v_obj, _ = load_mesh_file(head_obj)
            v_ply, _ = load_mesh_file(head_ply)
            self.assertEqual(v_obj.shape, v_ply.shape)

            obs = analyze_meshes_3d(head_mesh=head_obj, body_mesh=body_obj, target_height_m=1.69)
            self.assertTrue(obs.head_surface_rbf is not None and obs.head_surface_rbf.enabled)
            self.assertTrue(obs.body_surface_rbf is not None and obs.body_surface_rbf.enabled)
            self.assertAlmostEqual(obs.scalars["height_m"].value, 1.69, places=3)
            self.assertLess(obs.diagnostics["body"]["waist_to_hip_ratio_3d"], 0.78)
            self.assertGreater(obs.scalars["body.waist_taper_bias"].value, 0.15)


class TestBayesianFusionAndPipeline(unittest.TestCase):
    def test_domain_authority_fusion_and_conflict_detection(self) -> None:
        cv_obs = BackendObservation(
            backend_name="algorithmic_cv",
            scalars={
                "skin_ita_deg": ScalarEstimate(54.0, 0.90, "algorithmic_cv", sigma=5.0),
                "body.waist_taper_bias": ScalarEstimate(0.10, 0.65, "algorithmic_cv", sigma=0.28),
            },
            categories={"iris_color": CategoryEstimate("Blue", 0.90, "algorithmic_cv")},
        )
        vlm_obs = BackendObservation(
            backend_name="vlm",
            adult_age_flag=True,
            scalars={
                "age_years": ScalarEstimate(26.0, 0.88, "vlm", sigma=4.0),
                "skin_ita_deg": ScalarEstimate(32.0, 0.70, "vlm", sigma=9.0),  # Intentional conflict
                "body.waist_taper_bias": ScalarEstimate(0.20, 0.60, "vlm", sigma=0.28),
            },
            categories={
                "sex": CategoryEstimate("female", 0.95, "vlm"),
                "hairstyle_slug": CategoryEstimate("high_ponytail", 0.90, "vlm"),
                "iris_color": CategoryEstimate("Green", 0.70, "vlm"),
            },
        )
        mesh_obs = BackendObservation(
            backend_name="mesh3d",
            scalars={
                "body.waist_taper_bias": ScalarEstimate(0.82, 0.94, "mesh3d", sigma=0.12),
            },
        )
        prof = fuse_observations([cv_obs, vlm_obs, mesh_obs], profile_id="fusion_test")
        # CV dominates skin ITA & iris color; Mesh3D dominates 3D waist taper; VLM dominates age & hairstyle
        self.assertGreater(prof.appearance.skin_ita_deg, 46.0)
        self.assertEqual(prof.appearance.iris_color, "Blue")
        self.assertGreater(prof.phenotype.waist_taper_bias, 0.62)
        self.assertAlmostEqual(prof.age_years, 26.0, delta=0.5)
        self.assertEqual(prof.appearance.hairstyle_slug, "high_ponytail")
        self.assertGreaterEqual(prof.provenance.fusion_conflict_count, 2)

    def test_end_to_end_cli_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            face_p = make_synthetic_face_image(td_p / "face.png", add_freckles=True)
            body_p = make_synthetic_body_image(td_p / "body.png")
            head_obj = make_synthetic_head_obj(td_p / "head.obj")
            body_obj = make_synthetic_body_obj(td_p / "body.obj", height_m=1.69)
            vlm_json = td_p / "vlm.json"
            vlm_json.write_text(
                json.dumps(
                    {
                        "is_adult": True,
                        "age_years": {"value": 22.0, "confidence": 0.90},
                        "sex": {"value": "female", "confidence": 0.96},
                        "ancestry": {"value": "NorthernNortheasternEuropean", "confidence": 0.85},
                        "hairstyle_slug": {"value": "high_ponytail", "confidence": 0.92},
                        "hair_curl": {"value": "Type1B", "confidence": 0.85},
                    }
                ),
                encoding="utf-8",
            )
            out_json = td_p / "profile.json"
            out_cpp = td_p / "preset_stub.h"
            out_cli = td_p / "cli.txt"

            rc = pipeline_main(
                [
                    "--face", str(face_p),
                    "--body", str(body_p),
                    "--head-obj", str(head_obj),
                    "--body-obj", str(body_obj),
                    "--vlm-json", str(vlm_json),
                    "--target-height-m", "1.69",
                    "--profile-id", "synthetic_hannah_ci",
                    "--out", str(out_json),
                    "--out-cpp", str(out_cpp),
                    "--out-cli", str(out_cli),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_cpp.is_file())
            self.assertTrue(out_cli.is_file())

            loaded = CharacterFitProfile.from_json(out_json.read_text(encoding="utf-8"))
            self.assertEqual(loaded.provenance.active_backends, ["algorithmic_cv", "mesh3d", "vlm"])
            self.assertTrue(loaded.provenance.adult_age_verified)
            self.assertTrue(loaded.head_surface_rbf.enabled)
            self.assertTrue(loaded.body_surface_rbf.enabled)
            self.assertIn("--hairstyle high_ponytail", out_cli.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
