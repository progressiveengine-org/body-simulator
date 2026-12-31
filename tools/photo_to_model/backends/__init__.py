# SPDX-License-Identifier: AGPL-3.0-only
"""Photo-to-Model estimation backends: classical CV, pluggable VLM, and 3D mesh fitter."""

from .algorithmic_cv import analyze_photos_cv
from .vlm_adapter import (
    CachedReplayVLMProvider,
    GeminiVLMProvider,
    OfflineMockVLMProvider,
    OpenAICompatVLMProvider,
    VLMProvider,
    analyze_photos_vlm,
    build_anthropometric_prompt,
    parse_vlm_response_to_observation,
)
from .mesh3d_fitter import (
    External3DGeneratorHook,
    Http3DGeneratorHook,
    PrecomputedMeshHook,
    Subprocess3DGeneratorHook,
    analyze_meshes_3d,
    load_mesh_file,
    solve_wendland_c2_rbf,
    umeyama_similarity_alignment,
)

__all__ = [
    "analyze_photos_cv",
    "VLMProvider",
    "OfflineMockVLMProvider",
    "CachedReplayVLMProvider",
    "GeminiVLMProvider",
    "OpenAICompatVLMProvider",
    "build_anthropometric_prompt",
    "parse_vlm_response_to_observation",
    "analyze_photos_vlm",
    "External3DGeneratorHook",
    "PrecomputedMeshHook",
    "Subprocess3DGeneratorHook",
    "Http3DGeneratorHook",
    "load_mesh_file",
    "umeyama_similarity_alignment",
    "solve_wendland_c2_rbf",
    "analyze_meshes_3d",
]
