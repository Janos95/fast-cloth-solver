# fast-cloth-solver

CUDA (C++17) and WebGPU (WGSL) implementations of a **Two-Level Additive SPD preconditioned L-BFGS (`M = 6`)** implicit solver for cloth and tetrahedral FEM simulation, paired with a counting-sort spatial hash, clamped GPU $SE(3)$ rigid broadphase recentering, two-level narrowband compaction, and Displacement-Aware Truncation (DAT).

- **Live WebGPU Demo**: **https://janosmeny.com/fast-cloth-solver/** (interactive comparison against NeDO's WebGPU GNN across Manipulation, Cloth Sphere, and Squishy Ball)

## What's Included

- **CUDA C++17 (`src/`, `include/`, `benchmarks/`)**: Zero-Python, single-binary GPU solver using CUDA 12.8 conditional graphs and a GPU BVH body collider, supporting all 15 NeDO benchmark scenes.
- **WebGPU WGSL (`web/`)**: Portable pure-WGSL port of the solver (`web/shaders/cblbfgs.wgsl`, `web/shaders/broadphase.wgsl`, `web/engine_bridge.js`) with a live browser demo and headless Google Dawn benchmark (`web/bench_dawn.mjs`). Third-party NeDO baseline demo assets are not committed here and are fetched on demand via `./web/fetch_nedo_assets.sh`.

## CUDA Performance vs. NeDO (14 Benchmark Scenes)

Measured on an RTX 4070 Ti SUPER (`sm_89`) with matched NeDO YAML physics parameters (`ovf = 0`, median of 3 warm runs, pure GPU compute frame time in ms/frame; shorter is faster):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/cuda_benchmark_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/cuda_benchmark_light.png">
  <img alt="CUDA Frame Time: NeDO vs. L-BFGS across 14 benchmark scenes" src="docs/cuda_benchmark_light.png">
</picture>

## Quickstart

```bash
# CUDA build & benchmark (requires CUDA Toolkit 12.8+ and zlib)
make
./bench procedural                # 3 procedural scenes (no download)
./scripts/fetch_examples.sh       # fetch upstream NeDO scenes
./bench all --runs 3              # all 15 benchmark scenes

# WebGPU demo (requires a WebGPU-capable browser)
./web/fetch_nedo_assets.sh        # fetch NeDO baseline demo assets into web/vendor/ (+ derived 8K shirt)
python3 -m http.server 8000 --directory web
```
