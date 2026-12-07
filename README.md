# fast-cloth-solver

A standalone, zero-Python **CUDA C++17** analytical implicit cloth & tetrahedral FEM simulation engine built on **CUDA 12.8 Conditional Graphs** (`IF-ELSE`, `SWITCH`, `WHILE`), Compact Block-Diagonal Preconditioned **L-BFGS (CB-LBFGS)**, exact intersection-free **Displacement-Aware Truncation (DAT)**, GPU $SE(3)$ rigid broadphase recentering, and a watertight GPU **BVH** body collider.

Supports **all 15 NeDO benchmark scenes** (10 cloth + 5 volumetric tetrahedral FEM) directly from a single pure C++/CUDA binary (`./bench`) with zero Python, PyTorch, or Warp runtime dependencies.

## Architecture

- **`src/cuda_cloth.cu`** — GPU-resident 3-stream CUDA 12.8 conditional graph orchestrating full substeps with zero host synchronization:
  - **Concurrent Body || Broadphase+Predictor DAG**: watertight body BVH refit + temporal safe-ball query executes in parallel with GPU $SE(3)$ rigid recentering and predictor DAT.
  - **3-Way Concurrent Gradient + 3×3 Block-Diagonal Hessian**:
    - `vertex_grad_hdiag_kernel` || `build_contact_aabbs_kernel`
    - Cloth (`stretch_grad_kernel` + `bend_grad_kernel`) or Volumetric Tet (`tet_grad_hdiag_kernel`, 3D Stable Neo-Hookean) (+ `stitch_attach_grad_kernel`) || `cloth_ee_grad_kernel` || `cloth_vt_grad_kernel`
  - **Zero-Stack CB-LBFGS (`M = 6`)**: 1-vertex-per-thread warp-shuffle reduction (`48` regs, `0 B` stack) → 4-way parallel FP32 `6×6` shared-memory solve (`40` regs, `0 B` stack) → fused update + `S/Y` commit + DAT initialization.
  - **Two-Level Narrowband & 2-Stream Concurrent DAT**: VT and EE bounds/truncation, spatial hashing (dedicated VT/EE scratch buffers, surface-vertex-only VT queries for volumetric meshes), and warp-ballot narrowband compaction run concurrently.
- **`include/math_cuda.cuh`** — Coalesced `float4` `Vec3`/`AABB6` + `__ldg` read-only loaders, `Sym3` analytical 3×3 inversion, exact Ericson VT/EE closest-point, cubic contact + IPC-style smooth friction & Hessian, exact DAT separating planes & ball-budget projection, and FP32 Higham Frobenius-scaled polar $SE(3)$ decomposition.
- **`include/body_bvh_cuda.cuh`** — Host median-split BVH builder, single-pass bottom-up atomic GPU BVH refit, exact Baerentzen–Aanæs angle-weighted pseudonormals, and vectorized `float4` `__ldg` temporal safe-ball body query.
- **`include/spatial_hash_cuda.cuh`** — L2-resident $32^3$ counting-sort spatial hash (`128 KB` histogram) with 1-warp-per-query `__ballot_sync`/`__popc` direct pair emission and `float4.w`-packed vertex IDs.
- **`include/cuda_cloth.h`** — Plain `extern "C"` shared-library ABI (`libcuda_cloth.so`).
- **`include/npz_reader.hpp`** — Minimal header-only `.npz`/`.npy` reader (`-lz` only, handles stored/deflated ZIP64 and C/Fortran-order arrays).
- **`benchmarks/bench.cpp` & `benchmarks/scenes.hpp`** — Standalone benchmark CLI covering all 15 NeDO scenes.

## Quickstart

Requires **CUDA Toolkit 12.4+** (tested with **CUDA 12.8** + `g++-14`) and `zlib` (`-lz`).

```bash
# Build libcuda_cloth.so and ./bench (default ARCH=sm_89; override for sm_86/sm_90/etc.)
make

# 1) Run the 3 procedural benchmarks immediately (0 bytes downloaded)
./bench procedural

# 2) Fetch upstream NeDO example scenes (~295 MB) and run all 15 benchmarks
./scripts/fetch_examples.sh
./bench all

# Custom scene / iteration / early-exit sweeps
./bench sphere --iters 8
./bench sphere --iters 8 --tol 2e-6
./bench rumba ballet jump --data /path/to/nedo-examples
```

## Benchmarks (NVIDIA GeForce RTX 4070 Ti SUPER, `sm_89`)

Measured via `./bench all` (`ovf = 0` on all 15 scenes):

| Scene | Type | Verts | Faces / Tets | Substeps | `K` | Render FPS | ms / substep | Quality |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `sphere` (procedural) | cloth | 13,005 | 25,000 | 1,800 | 6 | **185.1 FPS** | `0.540 ms` | `bad=0.0000`, `p99=1.064` |
| `beam-mass-ratio` (procedural) | tet | 153 | 384 | 240 | 15 | **877.8 FPS** | `0.285 ms` | `bad=0.0000`, `minJ=1.000` |
| `beam-stiffness-ratio` (procedural) | tet | 153 | 384 | 240 | 15 | **834.2 FPS** | `0.300 ms` | `bad=0.0000`, `minJ=0.607` |
| `twist` | cloth | 2,500 | 4,802 | 600 | 8 | **311.6 FPS** | `0.321 ms` | `bad=0.0000`, `p99=1.174` |
| `franka` | cloth | 6,436 | 12,736 | 600 | 6 | **241.0 FPS** | `0.415 ms` | `bad=0.0000`, `p99=1.033` |
| `jump` | cloth | 8,410 | 16,526 | 600 | 6 | **239.2 FPS** | `0.418 ms` | `bad=0.0001`, `p99=1.132` |
| `rumba` | cloth | 15,656 | 29,456 | 600 | 6 | **123.9 FPS** | `0.673 ms` | `bad=0.0000`, `p99=1.130` |
| `ballet` | cloth | 20,832 | 40,889 | 600 | 6 | **87.4 FPS** | `1.144 ms` | `bad=0.0125`, `p99=1.585` |
| `breakdancing` | cloth | 14,024 | 27,443 | 600 | 8 | **74.7 FPS** | `1.339 ms` | `bad=0.0010`, `p99=1.257` |
| `two-layers` | cloth | 23,059 | 45,411 | 600 | 6 | **31.4 FPS** | `3.182 ms` | `bad=0.0050`, `p99=1.276` |
| `basketball` | cloth | 20,969 | 41,127 | 600 | 8 | **11.8 FPS** | `8.479 ms` | `bad=0.0883`, `p99=4.370` |
| `kick` | cloth | 30,464 | 58,687 | 600 | 15 | **10.1 FPS** | `8.238 ms` | `bad=0.0555`, `p99=2.097` |
| `teapot-flat` | tet | 1,510 | 6,288 | 480 | 5 | **2,326.4 FPS** | `0.107 ms` | `bad=0.0000`, `minJ=1.000` |
| `teapot-random` | tet | 1,510 | 6,288 | 600 | 15 | **274.2 FPS** | `0.365 ms` | `bad=0.1170` |
| `squishy-ball` | tet | 76,309 | 180,988 | 600 | 8 | **8.0 FPS** | `12.489 ms` | `bad=0.0000` |

On `sphere` (1,800 substeps, `rq=0.012`), varying `K` trades accuracy vs. throughput:
- `K = 8`: **149.9 FPS** (`0.667 ms/sub`, Step-301 `E - E* = 9.54e-07`, 40× tighter than NeDO `K=15`)
- `K = 6`: **185–191 FPS** (`0.524–0.540 ms/sub`, Step-301 `E - E* = 3.34e-06`, 11.5× tighter)
- `K = 5`: **216.1 FPS** (`0.463 ms/sub`, Step-301 `E - E* = 5.25e-06`)
- `K = 4`: **251.5 FPS** (`0.398 ms/sub`, Step-301 `E - E* = 8.82e-06`)
- `K <= 8` (`--tol 2e-6`): **194.3 FPS** (`365 FPS` settled)
