# `pe_gi` (QuasiRay C++26 Port) & Kitchen Variable-Viscosity Fluid Showcase

## 1. Upstream Reference & License Audit
- **Reference**: [`jordan-gibbs/QuasiRay`](https://github.com/jordan-gibbs/QuasiRay) (`0.2 alpha`, PR #3 merged `2026-12-21`: dynamic lighting, persistent directional world transport, interactive light spheres, rigid moving roots, photon-splatted glass caustics, ReSTIR GI, SVGF, TSR, SSS).
- **License**: **MIT License** (`Copyright (c) 2026 Jordan Gibbs`) — fully compatible with **AGPL-3.0-only** in Progressive Engine and Body Simulator when preserving the MIT copyright & permission notice in `NOTICE.md`.
- **Scene-Graph Synergy**: QuasiRay targets Three.js `r187` + WebGPU (`WGSL`), directly aligning with Progressive Engine's `three.js-r187`-compatible scene graph (`src/engine/`).

---

## 2. Progressive Engine Module Architecture (`pe_rhi_webgpu` + `pe_gi` + `pe_fluids`)

All modules are **additive, opt-in extensions** to Progressive Engine, preserving 100% compatibility with OpenGL ES 3 / WebGL 2 for DriveSim and legacy GPUs:

1. **`pe_rhi_webgpu` (Unified Standard `webgpu.h` Backend)**:
   - Native desktop/mobile (Linux/Windows/macOS/Android): `wgpu-native` or Dawn targeting Vulkan 1.4 / Metal / D3D12.
   - Browser WebAssembly: Emscripten WebGPU (`emdawnwebgpu`).
   - Allows the **exact same WGSL compute & render shaders** to execute identically on native GPUs and in WebGPU browsers without hardware ray-tracing extensions.
2. **`pe_gi` (QuasiRay++ in C++26)**:
   - Ports TypeScript host orchestration (`gpuSceneBvh.ts`, `meshToGaussianProxy.ts`, `hybridGaussianPtEngine.ts`, `worldTransport.ts`, `hdriEnvMap.ts`, `hardwareGovernor.ts`) into parallel C++26 on `pe_core::ThreadPool` (eliminating multi-second JS/TS startup warmups).
   - Reuses and extends QuasiRay's MIT WGSL passes: `bvhCommon`, `reconstructPos32`, `hybridTrace`, `restirGi`, `updateSurfelCache`, `worldTransport`, `glassTrace`, `traceDielectric`, `causticSplats`, `sssBlur`, `svgfTemporal`, `svgfAtrous`, `upsampleAndTaa`, `dofBokeh`, `autoExposure`.
   - **Three C++26 Body-Simulator & DriveSim Upgrades**:
     1. **Two-Level TLAS/BLAS with GPU Refit**: Removes the 15-rigid-root cap and allows per-frame deforming meshes (skin, garments, fluids, 500-body crowds) to refit BLAS AABBs in `< 0.3 ms` on compute shaders without full rebuilds.
     2. **Barycentric Mesh-Bound Surfels**: Anchors Gaussian GI surfels to `(mesh_id, tri_id, u, v)` rather than static world coordinates so indirect illumination tracks deforming bodies and swinging cloth stably.
     3. **Thin-Wall & Multi-Layer Biological SSS Integration**: Adds thickness-aware normal rejection in `updateSurfelCache.wgsl` (preventing light leaks across eyelids, ears, mucosa, and thin skirts) and plugs spectral melanin/hemoglobin SSS and Marschner/Chiang hair directly into the resolve pass.
3. **`pe_fluids` (Real-Time 3D Variable-Viscosity Fluid Compute Solver)**:
   - WGSL compute **PBF / IISPH + XSPH + Implicit Viscosity** supporting:
     - **Newtonian & Non-Newtonian Rheology**: Carreau-Yasuda / Casson shear-thinning viscosity (water, honey/glycerin, whole blood, viscoelastic mucus/gel with yield stress).
     - **Surface Tension & Wall Adhesion**: Akinci cohesion/adhesion forces producing realistic meniscus curvature against glass, Coanda attachment on pouring lips, and floating cohesive spheres in `0-G` microgravity.
     - **Optical Coupling with `pe_gi`**: Narrow-range bilateral depth smoothing + fluid thickness map + dual-dielectric glass/liquid ray tracing (`IOR_glass = 1.52`, `IOR_fluid = 1.333-1.48`, Beer-Lambert `attenuationColor` & `attenuationDistance`) + `causticSplats.wgsl` focused photon caustics on surrounding surfaces.

---

## 3. Flagship Technical Demo: Poly Haven Kitchen & Variable-Viscosity Glass

Before coupling fluids and GI to the full 206-bone human body, this self-contained showcase validates `pe_rhi_webgpu` + `pe_gi` + `pe_fluids` end-to-end:

### Scene Assets (100% CC0 Public Domain via Poly Haven)
- Kitchen countertop slice (wood/stone counter, backsplash, ceramic bowl, brushed metal faucet/utensil, fruit/props) + studio/daylight HDRI environment.
- Procedural high-precision double-walled glass vessel (`opticalGlass`, `IOR = 1.52`, exact inner/outer wall separation per QuasiRay's wine-bottle dielectric lesson).

### Interactive Controls & Validation Benchmarks
- **Fluid Presets (Live Rheology Swap)**:
  - `Water` (`0.001 Pa*s`, `IOR 1.333`, clear slight blue-green attenuation, rapid splashes & sharp caustics).
  - `Whole Blood` (Carreau-Yasuda shear-thinning `0.0035-0.056 Pa*s`, `IOR 1.37`, deep crimson Beer-Lambert absorption & wet residue on glass wall).
  - `Honey` (`5.0 Pa*s`, `IOR 1.49`, amber attenuation, viscous rope coiling when poured).
  - `Mucus / Gel` (viscoelastic shear-thinning + yield stress, sticky wall film & elastic filaments).
- **Dynamic Actions**: Pour stream into glass, tilt/slosh/shake glass, toggle `Earth Gravity (1g) <-> Microgravity (0g)` (cohesive floating refracting liquid orb with dynamic caustics).
- **Dynamic Lighting**: Drag point/area lights and adjust sun elevation live (`QuasiRay 0.2` dynamic relighting + real-time moving caustics across the wooden counter).
- **Performance Targets**: `>= 60 FPS` at `1080p` (with half-res or 640x360 trace grid + TSR) on desktop Vulkan/WebGPU, graceful fallback on WebGL 2 / GLES 3.
