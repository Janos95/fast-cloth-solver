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
