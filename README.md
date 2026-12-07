# fast-cloth-solver

A standalone, zero-Python **CUDA C++17** analytical implicit cloth & tetrahedral FEM simulation engine built on **CUDA 12.8 Conditional Graphs** (`IF-ELSE`, `SWITCH`, `WHILE`), Compact Block-Diagonal Preconditioned **L-BFGS (CB-LBFGS)**, **Displacement-Aware Truncation (DAT)**, GPU $SE(3)$ rigid broadphase recentering, and a GPU **BVH** body collider.

Supports all **15 NeDO benchmark scenes** (10 cloth + 5 volumetric tetrahedral FEM) directly from a single pure C++/CUDA binary (`./bench`) with zero Python, PyTorch, or Warp runtime dependencies.

## Architecture

- **`src/cuda_cloth.cu`** — GPU-resident CUDA 12.8 conditional graph orchestrating full substeps with zero host synchronization per substep:
  - **Body || Broadphase+Predictor DAG**: body BVH refit + temporal safe-ball query executes on an independent DAG branch alongside GPU $SE(3)$ rigid recentering and predictor DAT.
  - **Gradient + 3×3 Block-Diagonal Hessian**:
    - Cloth: fused block-partitioned `cloth_elastic_grad_kernel` (membrane stretch + dihedral bend + stitch/attachment springs) || `cloth_ee_grad_kernel` || `cloth_vt_grad_kernel`.
    - Volumetric Tet: `tet_grad_hdiag_kernel` (3D Stable Neo-Hookean + volumetric rank-1 SPD Hessian) with a linearized, zero-event graph path and zero pair-buffer allocation on contact-free scenes.
  - **Zero-Stack CB-LBFGS (`M = 6`)**: 1-vertex-per-thread warp-shuffle reduction (`48` regs, `0 B` stack) → 4-way block partial reduction + thread-0 FP32 `6×6` compact solve (`40` regs, `0 B` stack) → update + `S/Y` commit (+ fused direct update & loop condition on non-DAT scenes).
  - **Two-Level Narrowband & 2-Stream DAT**: VT and EE bounds/truncation, spatial hashing (dedicated VT/EE scratch buffers, surface-vertex-only VT queries for volumetric meshes), and warp-ballot narrowband compaction.
- **`include/math_cuda.cuh`** — Coalesced `float4` `Vec3`/`AABB6` + `__ldg` read-only loaders, `Sym3` analytical 3×3 inversion, Ericson VT/EE closest-point, cubic contact + IPC-style smooth friction, NeDO-matching DAT separating planes (`5%` min ratio, truncate-only-if-crossing), and FP32 Higham polar $SE(3)$ decomposition.
- **`include/body_bvh_cuda.cuh`** — Host median-split BVH builder, single-pass bottom-up atomic GPU BVH refit, angle-weighted pseudonormals, and temporal safe-ball body query (with unconditional deep-penetration search inside component bounds).
- **`include/spatial_hash_cuda.cuh`** — $32^3$ counting-sort spatial hash (`128 KB` histogram) with 1-warp-per-query CSR-filtered `__ballot_sync`/`__popc` pair emission and `float4.w`-packed vertex IDs.
- **`include/cuda_cloth.h`** — Plain `extern "C"` shared-library ABI (`libcuda_cloth.so`).
- **`include/npz_reader.hpp`** — Header-only `.npz`/`.npy` reader (`-lz` only, handles stored/deflated ZIP64 and C/Fortran-order arrays).
- **`benchmarks/bench.cpp` & `benchmarks/scenes.hpp`** — Standalone benchmark CLI covering all 15 NeDO scenes with host Morton vertex/element reordering and rest-distance exclusion filtering (`rest_exclusion_radius`).

## Quickstart

Requires **CUDA Toolkit 12.8+** (uses CUDA 12.8 conditional `SWITCH` graph nodes; tested with CUDA 12.8 + `g++-14`) and `zlib` (`-lz`).

```bash
# Build libcuda_cloth.so and ./bench (default ARCH=sm_89; override for sm_86/sm_90/etc.)
make

# 1) Run the 3 procedural benchmarks immediately (0 bytes downloaded)
./bench procedural

# 2) Fetch upstream NeDO example scenes (~295 MB) and run all 15 benchmarks
./scripts/fetch_examples.sh
./bench all --runs 3

# Run at NeDO's exact per-scene YAML iteration counts (--match-k)
./bench all --match-k --runs 3

# Custom scene / iteration / early-exit sweeps
./bench sphere --iters 8
./bench sphere --iters 8 --tol 2e-6
./bench rumba ballet jump --data /path/to/nedo-examples
```

## Benchmarks vs. Official NeDO (RTX 4070 Ti SUPER, `sm_89`)

Warm solver throughput with GPU-resident controls (5-step warmup, median of 3 runs for `fast-cloth-solver`, pure GPU compute timing excluding disk/metrics/rendering). All 15 scenes use matched NeDO YAML physics parameters (`query_radius`, `filter_rings`, `attachment_stiffness`, `stitch_stiffness`, `rest_exclusion_radius`, Morton reordering), with **`ovf = 0`** across every run.

Official NeDO baseline measured with `nedo.solver.Solver` + `checkpoints/2026-12-05.pt` on the same GPU and substep horizons, evaluated with the same final-frame edge-stretch (`< 0.5` or `> 1.5`) and tetrahedral Jacobian (`det(F) <= 0`, `minJ`) metrics:

| Scene | Type | Substeps | NeDO (`K`, FPS, `ms/sub`) | NeDO Quality | Ours Default (`K`, FPS, `ms/sub`) | Ours Quality | Speedup (Matched Quality) | Ours @ NeDO `K` (FPS) |
|---|---|---:|---:|---|---:|---|---:|---:|
| `sphere` | cloth | 1,800 | `K=15`, 25.0 (`3.993`) | `bad=0.0000`, `p99=1.066` | `K=6`, **165.8** (`0.603`) | `bad=0.0000`, `p99=1.065` | **6.6×** | **80.1** (3.2×) |
| `teapot-flat` | tet | 480 | `K=5`, 409.0 (`0.611`) | `inv=0.0000`, `minJ=1.000` | `K=5`, **2,347.8** (`0.106`) | `inv=0.0000`, `minJ=1.000` | **5.7×** | **2,347.3** (5.7×) |
| `beam-mass-ratio` | tet | 240 | `K=15`, 242.4 (`1.031`) | `inv=0.0000`, `minJ=1.000`, `e_p99=1.022` | `K=15`, **941.9** (`0.265`) | `inv=0.0000`, `minJ=1.000`, `e_p99=1.022` | **3.9×** | **924.5** (3.8×) |
| `breakdancing` | cloth | 600 | `K=15`, 23.2 (`4.313`) | `bad=0.0009`, `p99=1.257` | `K=8`, **85.8** (`1.166`) | `bad=0.0010`, `p99=1.260` | **3.7×** | **60.4** (2.6×) |
| `twist` *(prefix)* | cloth | 600 | `K=10`, 89.5 (`1.117`) | `bad=0.0000`, `p99=1.176` | `K=8`, **324.4** (`0.308`) | `bad=0.0000`, `p99=1.174` | **3.6×** | **264.0** (3.0×) |
| `beam-stiffness-ratio` | tet | 240 | `K=15`, 244.7 (`1.022`) | `inv=0.0000`, `minJ=0.624`, `e_bad=0.0270` | `K=15`, **872.6** (`0.286`) | `inv=0.0000`, `minJ=0.607`, `e_bad=0.0270` | **3.6×** | **871.2** (3.6×) |
| `franka` | cloth | 600 | `K=5`, 92.1 (`1.086`) | `bad=0.0000`, `p99=1.028` | `K=5`, **289.7** (`0.345`) | `bad=0.0000`, `p99=1.035` | **3.1×** | **289.7** (3.1×) |
| `rumba` | cloth | 600 | `K=5`, 48.6 (`1.714`) | `bad=0.0000`, `p99=1.134` | `K=5`, **128.6** (`0.648`) | `bad=0.0000`, `p99=1.134` | **2.6×** | **128.6** (2.6×) |
| `jump` | cloth | 600 | `K=5`, 89.1 (`1.123`) | `bad=0.0000`, `p99=1.116` | `K=5`, **191.4** (`0.522`) | `bad=0.0000`, `p99=1.139` | **2.1×** | **191.4** (2.1×) |
| `basketball` | cloth | 600 | `K=20`, 13.7 (`7.280`) | `bad=0.0017`, `p99=1.193` | `K=20`, **26.7** (`3.741`) | `bad=0.0012`, `p99=1.234` | **1.9×** | **26.8** (2.0×) |
| `squishy-ball` | tet | 600 | `K=15`, 5.2 (`19.352`) | `inv=0.0000`, `minJ=0.342`, `e_bad=0.0001` | `K=15`, **9.5** (`10.573`) | `inv=0.0000`, `minJ=0.218`, `e_bad=0.0004` | **1.8×** | **9.3** (1.8×) |
| `ballet` | cloth | 600 | `K=5`, 39.0 (`2.567`) | `bad=0.0000`, `p99=1.135` | `K=15`, **59.5** (`1.681`) | `bad=0.0000`, `p99=1.188` | **1.5×** | 96.2 *(bad=0.017)* |
| `two-layers` | cloth | 600 | `K=5`, 35.6 (`2.807`) | `bad=0.0000`, `p99=1.111` | `K=8`, **39.2** (`2.550`) | `bad=0.0001`, `p99=1.164` | **1.1×** | 8.3 *(diverges)* |
| `kick` *(kinematic)* | cloth | 600 | `K=40`, 3.1 (`26.559`) | `bad=0.0009`, `p99=1.282` | `K=40`, **8.9** (`9.373`) | `bad=0.0013`, `p99=1.297` | **2.9×** *(caveat)* | **8.9** (2.9×) |
| `teapot-random` | tet | 600 | `K=30`, 58.9 (`1.697`) | `inv=0.0000`, `minJ=0.999`, `e_bad=0.0000` | `K=30`, 140.1 (`0.714`) | `inv=0.1163`, `minJ=-0.000`, `e_bad=0.8053` | **N/A** *(fails)* | 140.1 *(fails)* |

### Methodological Notes & Known Limitations

- **`teapot-random` (quality failure)**: Stable Neo-Hookean energy has a strict local minimum at the collapsed configuration $F = 0$ ($\nabla\Psi(0) = 0,\; \nabla^2\Psi(0) = +\mu I \succ 0$). Starting from a uniformly random vertex cloud, our strict-descent CB-LBFGS solver contracts into that local minimum (`inv=11.6%`, `e_bad=80.5%`), whereas NeDO's learned optimizer escapes it (`inv=0%`, `minJ=0.999`).
- **`kick` (kinematic body only)**: Official `nedo/infer.py` enables `JointBody` (coupled cloth+body DAT) on `kick`. Both rows above use standard kinematic body `Solver` for an apples-to-apples solver comparison; `JointBody` is not yet implemented in `fast-cloth-solver`.
- **Horizons & metrics**: Garment scenes run 600-substep prefixes (e.g., `twist` covers 1 s / 60° of its 18 s winding); quality metrics above report final-frame stretch and tet Jacobian determinants rather than full-trajectory penetration/intersection audits.
- **Control overhead**: `bench.cpp` pre-uploads GPU-resident control sequences and dispatches a batch of CUDA graph launches with one sync, whereas NeDO's Python loop pays per-step control copy and dispatch overhead.

## WebGPU Backend & Live Dual-Engine Demo (`web/`)

- **Live Demo (GitHub Pages)**: **https://janosmeny.com/fast-cloth-solver/** (requires a WebGPU-capable browser such as Chrome, Edge, or Safari)

`web/` adds a portable, fused pure-WGSL **CB-LBFGS (`M = 6`)** WebGPU backend ([`web/shaders/cblbfgs.wgsl`](web/shaders/cblbfgs.wgsl), [`web/engine_bridge.js`](web/engine_bridge.js)) and recreates all 3 scenes from NeDO's published in-browser WebGPU demo ([`web/index.html`](web/index.html): **Manipulation** T-shirt folding `2K/3K/4K`, **Cloth Sphere**, and **Squishy Ball**) with a prominent top-of-page **Solver Engine toggle (`CB-LBFGS (Ours)` ↔ `NeDO (GNN)`)** and a **Benchmark Both** button.

- **Fused, minimum-spec-compliant WGSL**: strictly `<= 8` storage buffers per shader stage and `<= 4 KB` workgroup memory, zero float CAS loops (lock-free linked-list contact nodes carry both `vec3` gradient and exact normal+friction `Sym3` Hessian), interleaved `[grad.xyz, volVec.xyz]` tet-corner CSR gather (`wg=32`), shell/cloth static isotropic Hessian + gather path, iter-0 specialized fast path (skips reset/reduce/6×6 solve), 12-lane batched workgroup reduction with uniform `maxSlots` bound (`3.5×` fewer barriers), 4-way cooperative block reduction (`wg=256`), and a degree-normalized 1-ring symmetric graph low-pass filter (`iter < 5` on volumetric tets) for clean low-`K` bounce & resting convergence.
- **Apples-to-apples engine swap**: `DualEngineSolver` extends NeDO's published `NedoSolver` and shares 100% of the mesh, cloth/tet elasticity, VT/EE self-contact & Coulomb friction, BVH broadphase, DAT truncation, and PBR renderer—swapping only the optimizer & gradient/Hessian assembly.

### Running the WebGPU Demo & Dawn Benchmark

```bash
# 1) Fetch published NeDO squishy-ball demo runtime & assets into gitignored web/vendor/
./web/fetch_nedo_assets.sh

# 2) Serve locally in any WebGPU-capable browser (Chrome / Edge / Safari)
python3 -m http.server 8000 --directory web
# Open http://localhost:8000/

# 3) Run the headless Native WebGPU (Google Dawn / Vulkan) benchmark
#    (requires `npm install webgpu` in web/ or NODE_PATH)
node web/bench_dawn.mjs

# 4) Redeploy the static web demo to GitHub Pages (orphan `gh-pages` branch)
./web/deploy_pages.sh
```

### 3-Scene Dawn WebGPU Benchmark (RTX 4070 Ti SUPER, `K = 5` Default)

| Scene | Mesh | Substeps | WebGPU/Dawn `NeDO (GNN)` | WebGPU/Dawn `CB-LBFGS (Ours)` | Speedup |
|---|---|---:|---:|---:|---:|
| **Manipulation (T-shirt)** | `3,000` verts, `5,887` tris | 300 | 86.8 FPS (`1.152 ms/sub`) | **143.9 FPS** (`0.695 ms/sub`) | **1.66×** |
| **Cloth Sphere (3-layer)** | `2,883` verts, `5,400` tris | 1,500 | 272.2 FPS (`0.367 ms/sub`) | **434.6 FPS** (`0.230 ms/sub`) | **1.60×** |
| **Squishy Ball (`K=5`)** | `2,068` verts, `5,863` tets | 600 | 91.5 FPS (`1.093 ms/sub`) | **141.2 FPS** (`0.708 ms/sub`) | **1.54×** |
| **Squishy Ball (`K=10`)** | `2,068` verts, `5,863` tets | 600 | 60.5 FPS (`1.652 ms/sub`) | **95.1 FPS** (`1.052 ms/sub`) | **1.57×** |

### 3-Way Performance Comparison on `ball_2k.nedo` (RTX 4070 Ti SUPER)

Exact published browser demo mesh (`2,068` verts, `5,863` tets, `E = 100 kPa`, `nu = 0.4`, `dt = 1/300`, `600` substeps = `2.0 s` drop, `10` substeps per 30 Hz render frame, median of 3 runs, **0 inverted tets across every row**):

| `K` | WebGPU/Dawn `NeDO (GNN)` | WebGPU/Dawn `CB-LBFGS (Ours)` | Dawn CB-LBFGS vs. NeDO | Native CUDA `CB-LBFGS` | CUDA vs. Dawn CB-LBFGS |
|---:|---:|---:|---:|---:|---:|
| **5** | 91.4 FPS (`1.094 ms/sub`) | **123.4 FPS** (`0.810 ms/sub`) | **1.35×** | **433.0 FPS** (`0.231 ms/sub`) | **3.51×** *(see note)* |
| **10** | 60.5 FPS (`1.653 ms/sub`) | **89.9 FPS** (`1.113 ms/sub`) | **1.49×** | **252.9 FPS** (`0.395 ms/sub`) | **2.81×** |
| **20** | 35.1 FPS (`2.849 ms/sub`) | **59.4 FPS** (`1.683 ms/sub`) | **1.69×** | **117.5 FPS** (`0.851 ms/sub`) | **1.98×** |
| **30** | 24.7 FPS (`4.055 ms/sub`) | **43.3 FPS** (`2.308 ms/sub`) | **1.76×** | **85.4 FPS** (`1.171 ms/sub`) | **1.97×** |

- **GPU-timestamp profile impact (Dawn `timestamp-query` @ peak impact, step 120)**:
  - Fusing Gradient + 3×3 Hessian and replacing float CAS loops with lock-free contact nodes cut Gradient+Hessian from **`61.3 µs`** (9 kernels) to **`24–27 µs`** (5 kernels; self-contact VT+EE dropped **6.0×** from `35.4 µs` to `5.9 µs`).
  - Specializing `iter = 0` (`0.98 µs`) and batching `cblbfgs_reduce` into 12-lane trees with uniform `maxSlots` cut reduce from **`11.1 µs`** to **`1.3–5.9 µs`**, lifting end-to-end WebGPU throughput by **+21% to +23%** across all `K` and bringing steady-state WebGPU (`K = 20, 30`) within **~1.97×** of Native CUDA C++17.
- **Dawn benchmark notes**: Native Dawn runs with `enable-dawn-features=skip_validation` to measure true GPU Vulkan compute throughput (default `dawn.node` CPU validation adds ~30× host overhead); Dawn Vulkan reports `shader-f16=false`, so NeDO runs its FP32 `weights_9d.nedo` path (matching our FP32 CB-LBFGS). At `K=5, 10`, Native CUDA's larger speedup (`2.8×–3.5×`) also reflects fewer predictor/broadphase refreshes (CUDA's 1-pass predictor vs. WebGPU `NedoSolver`'s 8-pass predictor + per-iteration BVH refit).


