# Photo-to-Model Auto-Modeling Pipeline (`tools/photo_to_model`)

Multi-backend character auto-modeling foundation for Body Simulator (AGPL-3.0-only, strictly adults 18-95 years).

Unites three complementary paradigms under one confidence-weighted Bayesian fusion engine and exports a strict `CharacterFitProfile` JSON aligned 1:1 with `src/core/character_fit_profile.h`, `src/core/body_params.h`, `src/core/human_genotype.h`, and `bs_studio_render` CLI flags:

1. **Algorithmic / Classical CV (`backends/algorithmic_cv.py`)** -- zero external AI calls, deterministic, offline (PIL + NumPy; optional MediaPipe/OpenCV hooks when installed). Extracts color-constant skin Del Bino ITA deg, Fitzpatrick I-VI, eumelanin/pheomelanin, annular iris color, scalp hair root/tip gradient, freckle contrast index, craniofacial aspect ratios, and full-body silhouette anthropometry.
2. **Pluggable VLM Semantic Extractor (`backends/vlm_adapter.py`)** -- structured clinical-anthropometric JSON prompt, strict range clamping, hard minor rejection (`AdultAgeInvariantError`), and transports for `OfflineMockVLMProvider`, `CachedReplayVLMProvider` (`--vlm-json`), `GeminiVLMProvider` (`GEMINI_API_KEY`), and `OpenAICompatVLMProvider` (OpenAI / Ollama / vLLM).
3. **3D Mesh Reconstruction Fitter (`backends/mesh3d_fitter.py`)** -- loads `.obj`, `.ply` (ASCII/binary), and `.glb` head/body meshes (from Hunyuan3D / Tripo / Trellis / DECA / SMPL-X / photogrammetry), aligns to Body Simulator's canonical `BFAC0001` cranial and `BENV0002` standing frames via Umeyama similarity alignment, extracts 3D axial circumferences & craniofacial metrics, and solves compact C2 Wendland RBF surface residual fields compatible with `adapt_internal_anatomy_to_skin_shell()` (0.000 mm outer-skin drift).

## Quick Start

### 1. Run Offline Unit & Integration Tests
```bash
python3 tools/photo_to_model/test_pipeline.py
```

### 2. Pure Offline Algorithmic CV Only (Zero AI / Zero Network)
```bash
python3 -m tools.photo_to_model.pipeline \
  --face /path/to/front_portrait.png \
  --body /path/to/standing_body.png \
  --age 24 --sex female \
  --out /tmp/profile_cv.json
```

### 3. 3D Mesh Fitter Only (Head + Full-Body `.obj` / `.ply` / `.glb`)
```bash
python3 -m tools.photo_to_model.pipeline \
  --head-obj /path/to/head.obj \
  --body-obj /path/to/body.obj \
  --target-height-m 1.69 --age 22 --sex female \
  --profile-id hannah_demo \
  --out /tmp/profile_3d.json \
  --out-cpp /tmp/hannah_preset_stub.h
```

### 4. Full 3-Way Fusion (CV + VLM + 3D Mesh)
```bash
# Cached VLM replay (offline, deterministic):
python3 -m tools.photo_to_model.pipeline \
  --face /path/to/portrait.png \
  --body /path/to/standing_body.png \
  --head-obj /path/to/head.obj \
  --body-obj /path/to/body.obj \
  --vlm-json /path/to/vlm_response.json \
  --out /tmp/profile_fused.json

# Live Gemini VLM (reads GEMINI_API_KEY from environment; zero hardcoded keys):
export GEMINI_API_KEY="..."
python3 -m tools.photo_to_model.pipeline \
  --face /path/to/portrait.png \
  --vlm-provider gemini --vlm-model gemini-2.5-flash \
  --vlm-json /tmp/vlm_cache.json \
  --out /tmp/profile_gemini.json

# Local Ollama / vLLM OpenAI-compatible server:
python3 -m tools.photo_to_model.pipeline \
  --face /path/to/portrait.png \
  --vlm-provider openai --vlm-base-url http://localhost:11434/v1 \
  --vlm-model qwen2.5vl:7b \
  --out /tmp/profile_local_vlm.json
```

## Architecture & Invariants

- Full engineering specification: [docs/design/PHOTO_TO_MODEL_ARCHITECTURE.md](../../docs/design/PHOTO_TO_MODEL_ARCHITECTURE.md)
- C++26 header-only contract: [src/core/character_fit_profile.h](../../src/core/character_fit_profile.h)
- Strict adult-only bounds (`age_years in [18.0, 95.0]`) are enforced in both Python (`schema.py`, `vlm_adapter.py`, `fusion.py`) and C++ (`character_fit_profile.h`). Minors (`< 18.0` or `is_adult=false`) are rejected immediately and never silently clamped.
