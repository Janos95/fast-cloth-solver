#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "math_cuda.cuh"
#include "body_bvh_cuda.cuh"
#include "spatial_hash_cuda.cuh"

namespace nedo_cuda {

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err__), __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

// =========================================================================
// Device-resident Runtime & Engine State Structs
// =========================================================================

struct StepRuntime {
    const float* body_seq;   // nullptr if no body sequence provided
    const float* attach_seq; // nullptr if no per-step attachment targets
    const float* pin_seq;    // nullptr if no per-step moving pin targets
    int32_t step_idx;        // incremented by finish_step_kernel
    int32_t max_iters;       // K (e.g. 4, 6, 8)
    float early_exit_tol;    // 0.0f disables early exit
};

struct HashSlotScratch {
    float* cx; float* cy; float* cz;
    AABB6* uaabb;
    int32_t* keys;
    int32_t* cell_counts;    // HASH_CELLS (32768)
    int32_t* cell_offsets;   // HASH_CELLS + 1 (32769)
    int32_t* cell_cursors;   // HASH_CELLS (32768)
    int32_t* block_sums;     // 32
    int32_t* order;
    int32_t* v0; int32_t* v1; int32_t* v2;
    Vec3* p0; Vec3* p1; Vec3* p2;
    AABB6* paabb;
    int32_t* max_ext;
    float* inv_cell;
};

struct alignas(8) S2Entry {
    int32_t col;
    float w;
};

struct alignas(16) InvGTil {
    float gx, gy, gz, _pad;
    float i00, i11, i22, i01;
    float i02, i12, t00, t11;
    float t22, t01, t02, t12;
};

struct EngineState {
    int V, F, E, H;
    int n_body_comps;
    int vt_cap, ee_cap;
    int n_stitches, n_attach, n_pins;
    int n_tets, n_surf_v, predictor_gravity;
    int n_lbfgs_blocks;

    // Physics / material parameters
    float dt, inv_dt, inv_dt2, gravity, damping;
    float mu, bulk, slope;
    float tet_mu, tet_lam;
    float body_radius, body_stiffness, body_friction;
    float cloth_radius, cloth_stiffness, cloth_friction, fric_eps;
    float query_radius, dat_gamma, dat_radius, edge_eps, max_vert_disp;
    float alpha0, clear_thresh, gamma_max;
    float tl_w, tl_c0, tl_c1, vol_h_scale;
    float stitch_stiffness, attach_stiffness;

    // Static cloth / surface mesh
    const float* mass;
    const uint8_t* pinned;
    const int32_t* pin_ids;       // n_pins
    const int32_t* surf_verts;    // n_surf_v (nullable -> query all V)
    const int32_t* faces;         // 3*F
    const float* dm_inv;          // 4*F
    const float* face_area;       // F
    const int32_t* hinges;        // 4*H
    const float* bend_weight;     // H
    const int32_t* edges;         // 2*E
    const int32_t* s2_off;        // V + 1 (pre-squared symmetric free-DOF S^2 CSR)
    const S2Entry* s2_entries;    // nnz (8B coalesced {col, w})
    float* static_h;              // V (mutable at init/set_tets)
    const int32_t* vt_filt_off;
    const int32_t* vt_filt_tgt;
    const int32_t* ee_filt_off;
    const int32_t* ee_filt_tgt;

    // Optional volumetric tetrahedra (Stable Neo-Hookean)
    const int32_t* tets;          // 4*n_tets
    const float* tet_dm_inv;      // 9*n_tets (row-major 3x3)
    const float* tet_vol;         // n_tets (volume * stiffness_scale)

    // Optional stitches & attachments
    const int32_t* stitch_idx;    // 3*n_stitches
    const float* stitch_ratio;    // n_stitches
    const int32_t* attach_ids;    // n_attach
    Vec3* attach_targets;         // n_attach (updated per step if attach_seq != nullptr)

    // Body contact results (per-vertex x n_body_comps)
    const Vec3* body_pt;
    const Vec3* body_disp;
    const Vec3* body_norm;

    // Dynamic cloth / tet state
    Vec3* pos;
    Vec3* vel;
    Vec3* inertial;
    Vec3* pred_target;            // equals inertial unless predictor_gravity != 0
    Vec3* cand;
    Vec3* grad;
    float* hdiag;                 // 6*V
    const Vec3* pin_targets;      // nullable

    // Outer broadphase & SE(3) snapshot state
    Vec3* outer_ref;
    Vec3* outer_ref_base;
    PairI32* outer_vt;
    PairI32* outer_ee;
    int32_t* outer_counts;        // [0]=vt, [1]=ee, [2]=outer_valid, [3]=nb_valid, [4]=has_prev_pred, [5]=overflow

    // Two-level narrowband
    Vec3* sub_ref;
    Vec3* sub_ref_base;
    Vec3* prev_post_pred;
    float* r_v;
    AABB6* nb_f;                  // F
    AABB6* nb_e;                  // E
    PairI32* dat_vt;
    PairI32* dat_ee;
    PairI32* grad_vt;
    PairI32* grad_ee;
    int32_t* sub_counts;          // [0]=dat_vt, [1]=dat_ee, [2]=grad_vt, [3]=grad_ee

    // Contact / DAT scratch
    AABB6* c_v;                   // V
    AABB6* c_f;                   // F
    AABB6* c_e;                   // E
    Vec3* dat_disp;               // V
    float* fractions;             // V
    int32_t* flags;               // [0]=outer_ref, [1]=inner_ref, [2]=pred_inside

    // SE(3) reduction scratch (FP32 for 10x faster sm_89 atomics & polar solve!)
    float* se3_buf;               // [0..5]=means(6), [6..14]=H(9)
    float* se3_fbuf;              // [0..8]=R(9), [9..14]=lo/hi(6), [15]=cur_max2, [16]=se3_p0_max2, [17]=se3_both_max2

    // L-BFGS (M=6) + Two-Level Additive SPD Preconditioner scratch (FP32, interleaved!)
    Vec3* hist_prev;              // 3*V: [x_prev, g_prev, g_til_prev] contiguous per vert
    Vec3* hist_slots;             // 6*3*V: per slot a, [s, y, y_til] contiguous per vert
    InvGTil* inv_gtil;            // V: 64B cache-line [gTil, P^{-1}, (S^2 P)^{-1}]
    Vec3* tl_buf_a;               // V (z_out)
    float* lbfgs_partials;        // n_lbfgs_blocks * 64
    int32_t* lbfgs_si;            // 16: [0]=iter, [1]=count, [2..7]=order, [8]=write_slot
    float* lbfgs_sf;              // 64: [0]=step_scale, [1..36]=SY(6x6)
    float* lbfgs_wf;              // 64: summed 58 inner products
    float* lbfgs_coeffs;          // 16: [0..5]=cs, [6..11]=cy, [12]=gamma, [13]=neg_scale, [14]=gPg

    // Counters on GPU
    int64_t* counters;            // [0]=substeps, [1]=outer_ref, [2]=inner_ref, [3]=pred_in, [4]=total_iters
};

// =========================================================================
// Device Reduction Helpers
// =========================================================================

__device__ __forceinline__ int upper_tri_idx(int a, int b) {
    int lo = (a < b) ? a : b;
    int hi = (a < b) ? b : a;
    return 37 + lo * 6 - (lo * (lo - 1)) / 2 + (hi - lo);
}

__device__ __forceinline__ float warp_sum_f(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFF, v, off);
    return v;
}

__device__ __forceinline__ float warp_max_f(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFF, v, off));
    return v;
}

__device__ __forceinline__ float warp_min_f(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fminf(v, __shfl_xor_sync(0xFFFFFFFF, v, off));
    return v;
}

// =========================================================================
// Tiny Utility & Conditional Control Kernels
// =========================================================================

__global__ void set_cond_from_i32_kernel(const int32_t* flag, cudaGraphConditionalHandle h) {
    cudaGraphSetConditional(h, (*flag != 0) ? 1u : 0u);
}

__global__ void hash_reset_slot_kernel(int32_t* max_ext, int32_t* out_count) {
    *max_ext = 0;
    *out_count = 0;
}

__global__ void hash_clamp_count_kernel(int32_t* out_count, int32_t cap, int32_t* overflow_flag) {
    int c = *out_count;
    if (c > cap) {
        *out_count = cap;
        atomicOr(overflow_flag, 1);
    }
}

__global__ void copy_vec3_kernel(int n, const Vec3* src, Vec3* dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) st_vec3(dst, i, ld_vec3(src, i));
}

__global__ void outer_copy_ref_kernel(EngineState S, const Vec3* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) {
        S.counters[1] += 1; // outer_refreshes
        S.outer_counts[2] = 1; // outer_valid = 1
    }
    if (i < S.V) {
        Vec3 xi = ld_vec3(x, i);
        st_vec3(S.outer_ref, i, xi);
        st_vec3(S.outer_ref_base, i, xi);
    }
}

// =========================================================================
// Step Prepare & Finish Kernels
// =========================================================================

__global__ __launch_bounds__(256, 4)
void prepare_step_kernel(
    EngineState S,
    const StepRuntime* rt,
    int use_dat,
    int32_t* d_any_moved,
    cudaGraphConditionalHandle h_need_init_outer,
    cudaGraphConditionalHandle h_iter_while
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) {
        if (d_any_moved != nullptr) *d_any_moved = 0;
        S.counters[0] += 1;
        S.lbfgs_si[0] = 0;
        S.lbfgs_si[1] = 0;
        S.lbfgs_si[8] = -1;
        #pragma unroll
        for (int j = 0; j < 6; ++j) S.lbfgs_si[2 + j] = j;
        S.lbfgs_sf[0] = 1.0f;
        if (use_dat) {
            cudaGraphSetConditional(h_need_init_outer, (S.outer_counts[2] == 0) ? 1u : 0u);
        }
        cudaGraphSetConditional(h_iter_while, (rt->max_iters > 0) ? 1u : 0u);
    }
    if (i < S.n_attach && rt->attach_seq != nullptr && S.attach_targets != nullptr) {
        const float* a_xyz = rt->attach_seq + (size_t)rt->step_idx * (size_t)S.n_attach * 3;
        st_vec3(S.attach_targets, i, {a_xyz[3*i], a_xyz[3*i+1], a_xyz[3*i+2]});
    }
    if (i < S.n_pins && rt->pin_seq != nullptr && S.pin_ids != nullptr) {
        int vid = S.pin_ids[i];
        const float* p_xyz = rt->pin_seq + (size_t)rt->step_idx * (size_t)S.n_pins * 3;
        Vec3 pt = {p_xyz[3*i], p_xyz[3*i+1], p_xyz[3*i+2]};
        st_vec3(S.pos, vid, pt);
        st_vec3(S.inertial, vid, pt);
        if (S.predictor_gravity) st_vec3(S.pred_target, vid, pt);
    }
    if (i < S.V) {
        bool is_pin = (S.pinned[i] != 0);
        if (is_pin && rt->pin_seq != nullptr) {
            // handled cleanly by the pin_ids branch above (zero race!)
        } else if (is_pin) {
            Vec3 p = ld_vec3(S.pos, i);
            st_vec3(S.inertial, i, p);
            if (S.predictor_gravity) st_vec3(S.pred_target, i, p);
        } else {
            Vec3 p = ld_vec3(S.pos, i);
            Vec3 v = ld_vec3(S.vel, i);
            Vec3 in = p + v * (S.dt * S.damping);
            st_vec3(S.inertial, i, in);
            if (S.predictor_gravity) {
                Vec3 pt = in;
                pt.y -= S.gravity * S.dt * S.dt;
                st_vec3(S.pred_target, i, pt);
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void finish_step_kernel(EngineState S, StepRuntime* rt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) rt->step_idx += 1;
    if (i < S.V) {
        Vec3 c = ld_vec3(S.cand, i);
        Vec3 p = ld_vec3(S.pos, i);
        st_vec3(S.vel, i, (c - p) * S.inv_dt);
        st_vec3(S.pos, i, c);
    }
}

// =========================================================================
// GPU SE(3) Rigid-Body Recentering of outer_ref (0 host syncs!)
// =========================================================================

__global__ void se3_reset_kernel(EngineState S) {
    int t = threadIdx.x;
    if (t < 15) S.se3_buf[t] = 0.0f;
    if (t < 3) {
        S.se3_fbuf[9 + t] = 1e30f;
        S.se3_fbuf[12 + t] = -1e30f;
    }
    if (t == 0) {
        S.se3_fbuf[15] = 0.0f;
        S.se3_fbuf[16] = 0.0f;
        S.se3_fbuf[17] = 0.0f;
    }
}

__device__ __forceinline__ Vec3 clamped_se3_half(Vec3 a, Vec3 b, float dat_radius) {
    Vec3 h = (b - a) * 0.5f;
    float max_sh = 0.85f * dat_radius;
    float h2 = length_sq(h);
    if (h2 > max_sh * max_sh && h2 > 1e-24f) {
        h *= (max_sh * rsqrtf(h2));
    }
    return h;
}

__global__ __launch_bounds__(256, 4)
void se3_means_kernel(EngineState S) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    float dm = 0.0f;
    float rx = 0.0f, ry = 0.0f, rz = 0.0f, cx = 0.0f, cy = 0.0f, cz = 0.0f;
    if (i < S.V) {
        Vec3 a = ld_vec3_ro(S.pos, i), b = ld_vec3_ro(S.pred_target, i), oref = ld_vec3_ro(S.outer_ref, i);
        Vec3 ch = clamped_se3_half(a, b, S.dat_radius);
        Vec3 b_clamped = a + ch * 2.0f;
        dm = fmaxf(length_sq(a - oref), length_sq(b_clamped - oref));
        Vec3 rb = ld_vec3_ro(S.outer_ref_base, i);
        Vec3 mid = a + ch;
        rx = rb.x; ry = rb.y; rz = rb.z;
        cx = mid.x; cy = mid.y; cz = mid.z;
    }
    dm = warp_max_f(dm);
    rx = warp_sum_f(rx); ry = warp_sum_f(ry); rz = warp_sum_f(rz);
    cx = warp_sum_f(cx); cy = warp_sum_f(cy); cz = warp_sum_f(cz);
    if (lane == 0) {
        if (dm > 0.0f) atomicMaxFloat(&S.se3_fbuf[15], dm);
        atomicAdd(&S.se3_buf[0], rx); atomicAdd(&S.se3_buf[1], ry); atomicAdd(&S.se3_buf[2], rz);
        atomicAdd(&S.se3_buf[3], cx); atomicAdd(&S.se3_buf[4], cy); atomicAdd(&S.se3_buf[5], cz);
    }
}

__global__ void se3_decide_kernel(EngineState S, cudaGraphConditionalHandle h_do_se3) {
    float safe_r2 = (S.dat_radius * 0.78f) * (S.dat_radius * 0.78f);
    cudaGraphSetConditional(h_do_se3, (S.se3_fbuf[15] >= safe_r2) ? 1u : 0u);
}

__global__ __launch_bounds__(256, 4)
void se3_cov_kernel(EngineState S) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    float inv_n = 1.0f / (float)S.V;
    float mrx = S.se3_buf[0] * inv_n, mry = S.se3_buf[1] * inv_n, mrz = S.se3_buf[2] * inv_n;
    float mcx = S.se3_buf[3] * inv_n, mcy = S.se3_buf[4] * inv_n, mcz = S.se3_buf[5] * inv_n;
    float h0=0, h1=0, h2=0, h3=0, h4=0, h5=0, h6=0, h7=0, h8=0;
    if (i < S.V) {
        Vec3 a = ld_vec3_ro(S.pos, i), b = ld_vec3_ro(S.pred_target, i), rb = ld_vec3_ro(S.outer_ref_base, i);
        Vec3 mid = a + clamped_se3_half(a, b, S.dat_radius);
        float dx = mid.x - mcx, dy = mid.y - mcy, dz = mid.z - mcz;
        float px = rb.x - mrx, py = rb.y - mry, pz = rb.z - mrz;
        h0 = dx*px; h1 = dx*py; h2 = dx*pz;
        h3 = dy*px; h4 = dy*py; h5 = dy*pz;
        h6 = dz*px; h7 = dz*py; h8 = dz*pz;
    }
    h0 = warp_sum_f(h0); h1 = warp_sum_f(h1); h2 = warp_sum_f(h2);
    h3 = warp_sum_f(h3); h4 = warp_sum_f(h4); h5 = warp_sum_f(h5);
    h6 = warp_sum_f(h6); h7 = warp_sum_f(h7); h8 = warp_sum_f(h8);
    if (lane == 0) {
        atomicAdd(&S.se3_buf[6], h0); atomicAdd(&S.se3_buf[7], h1); atomicAdd(&S.se3_buf[8], h2);
        atomicAdd(&S.se3_buf[9], h3); atomicAdd(&S.se3_buf[10], h4); atomicAdd(&S.se3_buf[11], h5);
        atomicAdd(&S.se3_buf[12], h6); atomicAdd(&S.se3_buf[13], h7); atomicAdd(&S.se3_buf[14], h8);
    }
}

__global__ void se3_solve_polar_kernel(EngineState S) {
    float H[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) H[k] = S.se3_buf[6 + k];
    float R[9];
    if (solve_polar_se3_f32(H, R)) {
        #pragma unroll
        for (int k = 0; k < 9; ++k) S.se3_fbuf[k] = R[k];
    } else {
        S.se3_fbuf[0]=1; S.se3_fbuf[1]=0; S.se3_fbuf[2]=0;
        S.se3_fbuf[3]=0; S.se3_fbuf[4]=1; S.se3_fbuf[5]=0;
        S.se3_fbuf[6]=0; S.se3_fbuf[7]=0; S.se3_fbuf[8]=1;
    }
}

__global__ __launch_bounds__(256, 4)
void se3_cheb_bounds_kernel(EngineState S) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    float r0=S.se3_fbuf[0], r1=S.se3_fbuf[1], r2=S.se3_fbuf[2];
    float r3=S.se3_fbuf[3], r4=S.se3_fbuf[4], r5=S.se3_fbuf[5];
    float r6=S.se3_fbuf[6], r7=S.se3_fbuf[7], r8=S.se3_fbuf[8];
    float lox = 1e30f, loy = 1e30f, loz = 1e30f;
    float hix = -1e30f, hiy = -1e30f, hiz = -1e30f;
    if (i < S.V) {
        Vec3 rb = ld_vec3(S.outer_ref_base, i);
        Vec3 rot = {r0*rb.x + r1*rb.y + r2*rb.z, r3*rb.x + r4*rb.y + r5*rb.z, r6*rb.x + r7*rb.y + r8*rb.z};
        Vec3 a = ld_vec3(S.pos, i);
        Vec3 b_clamped = a + clamped_se3_half(a, ld_vec3(S.pred_target, i), S.dat_radius) * 2.0f;
        Vec3 d0 = a - rot;
        Vec3 d1 = b_clamped - rot;
        lox = fminf(d0.x, d1.x); hix = fmaxf(d0.x, d1.x);
        loy = fminf(d0.y, d1.y); hiy = fmaxf(d0.y, d1.y);
        loz = fminf(d0.z, d1.z); hiz = fmaxf(d0.z, d1.z);
    }
    lox = warp_min_f(lox); loy = warp_min_f(loy); loz = warp_min_f(loz);
    hix = warp_max_f(hix); hiy = warp_max_f(hiy); hiz = warp_max_f(hiz);
    if (lane == 0) {
        atomicMinFloat(&S.se3_fbuf[9], lox); atomicMinFloat(&S.se3_fbuf[10], loy); atomicMinFloat(&S.se3_fbuf[11], loz);
        atomicMaxFloat(&S.se3_fbuf[12], hix); atomicMaxFloat(&S.se3_fbuf[13], hiy); atomicMaxFloat(&S.se3_fbuf[14], hiz);
    }
}

__global__ __launch_bounds__(256, 4)
void se3_verify_kernel(EngineState S) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    float r0=S.se3_fbuf[0], r1=S.se3_fbuf[1], r2=S.se3_fbuf[2];
    float r3=S.se3_fbuf[3], r4=S.se3_fbuf[4], r5=S.se3_fbuf[5];
    float r6=S.se3_fbuf[6], r7=S.se3_fbuf[7], r8=S.se3_fbuf[8];
    Vec3 tc = {0.5f * (S.se3_fbuf[9] + S.se3_fbuf[12]),
               0.5f * (S.se3_fbuf[10] + S.se3_fbuf[13]),
               0.5f * (S.se3_fbuf[11] + S.se3_fbuf[14])};
    float lp0 = 0.0f, lboth = 0.0f;
    if (i < S.V) {
        Vec3 rb = ld_vec3(S.outer_ref_base, i);
        Vec3 nr = {r0*rb.x + r1*rb.y + r2*rb.z + tc.x,
                   r3*rb.x + r4*rb.y + r5*rb.z + tc.y,
                   r6*rb.x + r7*rb.y + r8*rb.z + tc.z};
        Vec3 a = ld_vec3(S.pos, i);
        Vec3 b_clamped = a + clamped_se3_half(a, ld_vec3(S.pred_target, i), S.dat_radius) * 2.0f;
        float d0 = length_sq(a - nr);
        float d1 = length_sq(b_clamped - nr);
        lp0 = d0;
        lboth = fmaxf(d0, d1);
    }
    lp0 = warp_max_f(lp0); lboth = warp_max_f(lboth);
    if (lane == 0) {
        atomicMaxFloat(&S.se3_fbuf[16], lp0);
        atomicMaxFloat(&S.se3_fbuf[17], lboth);
    }
}

__global__ __launch_bounds__(256, 4)
void se3_commit_kernel(EngineState S) {
    float max_p0_r2 = (S.dat_radius * 0.99f) * (S.dat_radius * 0.99f);
    if (S.se3_fbuf[16] >= max_p0_r2 || S.se3_fbuf[17] >= S.se3_fbuf[15]) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= S.V) return;
    float r0=S.se3_fbuf[0], r1=S.se3_fbuf[1], r2=S.se3_fbuf[2];
    float r3=S.se3_fbuf[3], r4=S.se3_fbuf[4], r5=S.se3_fbuf[5];
    float r6=S.se3_fbuf[6], r7=S.se3_fbuf[7], r8=S.se3_fbuf[8];
    Vec3 tc = {0.5f * (S.se3_fbuf[9] + S.se3_fbuf[12]),
               0.5f * (S.se3_fbuf[10] + S.se3_fbuf[13]),
               0.5f * (S.se3_fbuf[11] + S.se3_fbuf[14])};
    Vec3 rb = ld_vec3(S.outer_ref_base, i);
    Vec3 nr = {r0*rb.x + r1*rb.y + r2*rb.z + tc.x,
               r3*rb.x + r4*rb.y + r5*rb.z + tc.y,
               r6*rb.x + r7*rb.y + r8*rb.z + tc.z};
    st_vec3(S.outer_ref, i, nr);
}

// =========================================================================
// Two-Level Narrowband Build & Concurrent VT || EE Compaction Kernels
// =========================================================================

__global__ __launch_bounds__(256, 4)
void nb_prep_build_kernel(EngineState S, const Vec3* c_pos) {
    __shared__ int s_use_prev;
    if (threadIdx.x == 0) s_use_prev = (S.outer_counts[4] != 0) ? 1 : 0;
    __syncthreads();
    bool use_prev = (s_use_prev != 0);

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) {
        S.outer_counts[3] = 1; // nb_valid = 1
        S.sub_counts[0] = 0; S.sub_counts[1] = 0;
        S.sub_counts[2] = 0; S.sub_counts[3] = 0;
    }
    if (i < S.V) {
        float min_r = fminf(0.0018f, S.dat_radius);
        Vec3 cp = ld_vec3(c_pos, i);
        st_vec3(S.sub_ref, i, cp);
        st_vec3(S.sub_ref_base, i, cp);
        float disp_r = use_prev
            ? (2.2f * length(ld_vec3(S.pos, i) - ld_vec3(S.prev_post_pred, i)) + 0.0005f)
            : min_r;
        S.r_v[i] = clampf(disp_r, min_r, S.dat_radius);
        st_vec3(S.prev_post_pred, i, cp);
    }
}

__global__ __launch_bounds__(256, 4)
void nb_prep_expand_kernel(EngineState S, const Vec3* c_pos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) {
        S.counters[2] += 1; // inner_refreshes
        S.sub_counts[0] = 0; S.sub_counts[1] = 0;
        S.sub_counts[2] = 0; S.sub_counts[3] = 0;
    }
    if (i < S.V) {
        Vec3 cp = ld_vec3(c_pos, i);
        float moved = length(cp - ld_vec3(S.sub_ref, i));
        float r = S.r_v[i];
        if (moved >= r * 0.70f) {
            r = fminf(S.dat_radius, fmaxf(r * 3.0f, moved * 2.2f + 0.0010f));
        }
        st_vec3(S.sub_ref, i, cp);
        st_vec3(S.sub_ref_base, i, cp);
        S.r_v[i] = r;
    }
}

__global__ __launch_bounds__(256, 4)
void nb_build_face_aabbs_kernel(EngineState S) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= S.F) return;
    int a = S.faces[3*f], b = S.faces[3*f+1], c = S.faces[3*f+2];
    Vec3 pa = ld_vec3(S.sub_ref, a), pb = ld_vec3(S.sub_ref, b), pc = ld_vec3(S.sub_ref, c);
    Vec3 lo = vmin(pa, vmin(pb, pc)), hi = vmax(pa, vmax(pb, pc));
    float fr = fmaxf(S.r_v[a], fmaxf(S.r_v[b], S.r_v[c]));
    st_aabb6(S.nb_f, f, lo.x, lo.y, lo.z, fr, hi.x, hi.y, hi.z);
}

__global__ __launch_bounds__(256, 4)
void nb_build_edge_aabbs_kernel(EngineState S) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= S.E) return;
    int a = S.edges[2*e], b = S.edges[2*e+1];
    Vec3 pa = ld_vec3(S.sub_ref, a), pb = ld_vec3(S.sub_ref, b);
    Vec3 lo = vmin(pa, pb), hi = vmax(pa, pb);
    float er = fmaxf(S.r_v[a], S.r_v[b]);
    st_aabb6(S.nb_e, e, lo.x, lo.y, lo.z, er, hi.x, hi.y, hi.z);
}

__global__ __launch_bounds__(256, 4)
void nb_compact_vt_kernel(EngineState S) {
    int n_ovt = S.outer_counts[0];
    if (n_ovt <= 0) return;
    int n_pad = (n_ovt + 31) & ~31;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int lane = threadIdx.x & 31;

    for (int k = tid; k < n_pad; k += stride) {
        int v = 0, f = 0;
        bool k_grad = false, k_dat = false;
        if (k < n_ovt) {
            PairI32 pr = S.outer_vt[k];
            v = pr.a; f = pr.b;
            Vec3 pv = ld_vec3_ro(S.sub_ref, v);
            float4 flo, fhi;
            ld_aabb6_ro(S.nb_f, f, flo, fhi);
            float m_dat = __ldg(S.r_v + v) + flo.w + 1.0e-4f;
            float m_grad = m_dat + S.cloth_radius * 1.05f;
            if (aabb6_point_dist_sq(flo, fhi, pv) <= m_grad * m_grad) {
                Vec3 a = ld_vec3_ro(S.sub_ref, __ldg(S.faces + 3*f));
                Vec3 b = ld_vec3_ro(S.sub_ref, __ldg(S.faces + 3*f + 1));
                Vec3 c = ld_vec3_ro(S.sub_ref, __ldg(S.faces + 3*f + 2));
                float d2 = triangle_dist_sq(pv, a, b, c);
                k_grad = (d2 <= m_grad * m_grad);
                k_dat = (d2 <= m_dat * m_dat);
            }
        }
        unsigned mg = __ballot_sync(0xFFFFFFFF, k_grad);
        if (mg != 0u) {
            int ng = __popc(mg), base = 0;
            if (lane == 0) base = atomicAdd(&S.sub_counts[2], ng);
            base = __shfl_sync(0xFFFFFFFF, base, 0);
            int dst = base + __popc(mg & ((1u << lane) - 1u));
            if (k_grad && dst < S.vt_cap) S.grad_vt[dst] = {v, f};
        }
        unsigned md = __ballot_sync(0xFFFFFFFF, k_dat);
        if (md != 0u) {
            int nd = __popc(md), base = 0;
            if (lane == 0) base = atomicAdd(&S.sub_counts[0], nd);
            base = __shfl_sync(0xFFFFFFFF, base, 0);
            int dst = base + __popc(md & ((1u << lane) - 1u));
            if (k_dat && dst < S.vt_cap) S.dat_vt[dst] = {v, f};
        }
    }
}

__global__ __launch_bounds__(256, 4)
void nb_compact_ee_kernel(EngineState S) {
    int n_oee = S.outer_counts[1];
    if (n_oee <= 0) return;
    int n_pad = (n_oee + 31) & ~31;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int lane = threadIdx.x & 31;

    for (int k = tid; k < n_pad; k += stride) {
        int ea = 0, eb = 0;
        bool k_grad = false, k_dat = false;
        if (k < n_oee) {
            PairI32 pr = S.outer_ee[k];
            ea = pr.a; eb = pr.b;
            float4 alo, ahi, blo, bhi;
            ld_aabb6_ro(S.nb_e, ea, alo, ahi);
            ld_aabb6_ro(S.nb_e, eb, blo, bhi);
            float m_dat = alo.w + blo.w + 1.0e-4f;
            float m_grad = m_dat + S.cloth_radius * 1.05f;
            if (aabb6_dist_sq(alo, ahi, blo, bhi) <= m_grad * m_grad) {
                Vec3 a0 = ld_vec3_ro(S.sub_ref, __ldg(S.edges + 2*ea));
                Vec3 a1 = ld_vec3_ro(S.sub_ref, __ldg(S.edges + 2*ea + 1));
                Vec3 b0 = ld_vec3_ro(S.sub_ref, __ldg(S.edges + 2*eb));
                Vec3 b1 = ld_vec3_ro(S.sub_ref, __ldg(S.edges + 2*eb + 1));
                float d2 = segment_dist_sq(a0, a1, b0, b1, S.edge_eps);
                k_grad = (d2 <= m_grad * m_grad);
                k_dat = (d2 <= m_dat * m_dat);
            }
        }
        unsigned mg = __ballot_sync(0xFFFFFFFF, k_grad);
        if (mg != 0u) {
            int ng = __popc(mg), base = 0;
            if (lane == 0) base = atomicAdd(&S.sub_counts[3], ng);
            base = __shfl_sync(0xFFFFFFFF, base, 0);
            int dst = base + __popc(mg & ((1u << lane) - 1u));
            if (k_grad && dst < S.ee_cap) S.grad_ee[dst] = {ea, eb};
        }
        unsigned md = __ballot_sync(0xFFFFFFFF, k_dat);
        if (md != 0u) {
            int nd = __popc(md), base = 0;
            if (lane == 0) base = atomicAdd(&S.sub_counts[1], nd);
            base = __shfl_sync(0xFFFFFFFF, base, 0);
            int dst = base + __popc(md & ((1u << lane) - 1u));
            if (k_dat && dst < S.ee_cap) S.dat_ee[dst] = {ea, eb};
        }
    }
}

__global__ void nb_clamp_counts_kernel(EngineState S, int set_has_prev) {
    if (set_has_prev) S.outer_counts[4] = 1;
    if (S.sub_counts[0] > S.vt_cap) { S.sub_counts[0] = S.vt_cap; atomicOr(&S.outer_counts[5], 1); }
    if (S.sub_counts[1] > S.ee_cap) { S.sub_counts[1] = S.ee_cap; atomicOr(&S.outer_counts[5], 1); }
    if (S.sub_counts[2] > S.vt_cap) { S.sub_counts[2] = S.vt_cap; atomicOr(&S.outer_counts[5], 1); }
    if (S.sub_counts[3] > S.ee_cap) { S.sub_counts[3] = S.ee_cap; atomicOr(&S.outer_counts[5], 1); }
}

// =========================================================================
// Predictor Inside Check & DAT Kernels (2-Stream Concurrent VT || EE!)
// =========================================================================

__global__ void pred_init_flag_kernel(EngineState S) {
    S.flags[2] = (S.outer_counts[3] != 0) ? 1 : 0;
}

__global__ __launch_bounds__(256, 4)
void pred_check_inside_kernel(EngineState S) {
    if (S.flags[2] == 0) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int out = 0;
    if (i < S.V) {
        float lim = S.r_v[i] * 0.90f;
        float lim2 = lim * lim;
        Vec3 sr = ld_vec3(S.sub_ref, i);
        if (length_sq(ld_vec3(S.pos, i) - sr) >= lim2 ||
            length_sq(ld_vec3(S.pred_target, i) - sr) >= lim2) {
            out = 1;
        }
    }
    if (__any_sync(0xFFFFFFFF, out != 0) && (threadIdx.x & 31) == 0) {
        S.flags[2] = 0;
    }
}

__global__ __launch_bounds__(256, 4)
void dat_prep_from_prop_kernel(
    EngineState S,
    const Vec3* prop,
    const Vec3* orig,
    const int32_t* vt_cnt_ptr,
    const int32_t* ee_cnt_ptr,
    int count_pred_hit,
    cudaGraphConditionalHandle h_has_pairs
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) {
        if (count_pred_hit) S.counters[3] += 1;
        S.flags[0] = 0;
        S.flags[1] = 0;
        cudaGraphSetConditional(h_has_pairs, ((*vt_cnt_ptr + *ee_cnt_ptr) > 0) ? 1u : 0u);
    }
    if (i < S.V) {
        Vec3 p = ld_vec3(orig, i);
        Vec3 d = ld_vec3(prop, i) - p;
        st_vec3(S.dat_disp, i, d);
        S.fractions[i] = 1.0f;
        Vec3 blo, bhi;
        dat_expand_box(p, p, length(d), blo, bhi);
        st_aabb6(S.c_v, i, blo.x, blo.y, blo.z, 0.0f, bhi.x, bhi.y, bhi.z);
    }
}

__global__ __launch_bounds__(256, 4)
void dat_build_face_bounds_kernel(EngineState S, const Vec3* orig, const int32_t* vt_cnt_ptr) {
    if (*vt_cnt_ptr <= 0) return;
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= S.F) return;
    int a = S.faces[3*f], b = S.faces[3*f+1], c = S.faces[3*f+2];
    Vec3 pa = ld_vec3(orig, a), pb = ld_vec3(orig, b), pc = ld_vec3(orig, c);
    Vec3 lo = vmin(pa, vmin(pb, pc)), hi = vmax(pa, vmax(pb, pc));
    float mot = sqrtf(fmaxf(length_sq(ld_vec3(S.dat_disp, a)),
                      fmaxf(length_sq(ld_vec3(S.dat_disp, b)), length_sq(ld_vec3(S.dat_disp, c)))));
    Vec3 blo, bhi; dat_expand_box(lo, hi, mot, blo, bhi);
    st_aabb6(S.c_f, f, blo.x, blo.y, blo.z, 0.0f, bhi.x, bhi.y, bhi.z);
}

__global__ __launch_bounds__(256, 4)
void dat_build_edge_bounds_kernel(EngineState S, const Vec3* orig, const int32_t* ee_cnt_ptr) {
    if (*ee_cnt_ptr <= 0) return;
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= S.E) return;
    int a = S.edges[2*e], b = S.edges[2*e+1];
    Vec3 pa = ld_vec3(orig, a), pb = ld_vec3(orig, b);
    Vec3 lo = vmin(pa, pb), hi = vmax(pa, pb);
    float mot = sqrtf(fmaxf(length_sq(ld_vec3(S.dat_disp, a)), length_sq(ld_vec3(S.dat_disp, b))));
    Vec3 blo, bhi; dat_expand_box(lo, hi, mot, blo, bhi);
    st_aabb6(S.c_e, e, blo.x, blo.y, blo.z, 0.0f, bhi.x, bhi.y, bhi.z);
}

__global__ __launch_bounds__(128, 6)
void dat_vt_truncate_kernel(
    EngineState S, const Vec3* orig, const PairI32* vt_list, const int32_t* vt_cnt_ptr
) {
    int n_vt = *vt_cnt_ptr;
    if (n_vt <= 0) return;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int k = tid; k < n_vt; k += stride) {
        PairI32 pr = vt_list[k];
        int v = pr.a, f = pr.b;
        float4 vlo, vhi, flo, fhi;
        ld_aabb6_ro(S.c_v, v, vlo, vhi);
        ld_aabb6_ro(S.c_f, f, flo, fhi);
        if (!aabb6_overlap(vlo, vhi, flo, fhi)) continue;
        int t0 = __ldg(S.faces + 3*f), t1 = __ldg(S.faces + 3*f + 1), t2 = __ldg(S.faces + 3*f + 2);
        Vec3 dv = ld_vec3_ro(S.dat_disp, v);
        Vec3 dt0 = ld_vec3_ro(S.dat_disp, t0), dt1 = ld_vec3_ro(S.dat_disp, t1), dt2 = ld_vec3_ro(S.dat_disp, t2);
        if (length_sq(dv) == 0.0f && length_sq(dt0) == 0.0f && length_sq(dt1) == 0.0f && length_sq(dt2) == 0.0f) continue;
        Vec3 pv = ld_vec3_ro(orig, v), p0 = ld_vec3_ro(orig, t0), p1 = ld_vec3_ro(orig, t1), p2 = ld_vec3_ro(orig, t2);
        Vec3 n, pl; float eps;
        if (vt_division_plane(pv, dv, p0, dt0, p1, dt1, p2, dt2, n, pl, eps)) {
            atomicMinPosFloat(&S.fractions[v], plane_truncation_t(pv, dv, n, pl, S.dat_gamma, eps));
            atomicMinPosFloat(&S.fractions[t0], plane_truncation_t(p0, dt0, -n, pl, S.dat_gamma, eps));
            atomicMinPosFloat(&S.fractions[t1], plane_truncation_t(p1, dt1, -n, pl, S.dat_gamma, eps));
            atomicMinPosFloat(&S.fractions[t2], plane_truncation_t(p2, dt2, -n, pl, S.dat_gamma, eps));
        }
    }
}

__global__ __launch_bounds__(128, 4)
void dat_ee_truncate_kernel(
    EngineState S, const Vec3* orig, const PairI32* ee_list, const int32_t* ee_cnt_ptr
) {
    int n_ee = *ee_cnt_ptr;
    if (n_ee <= 0) return;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int k = tid; k < n_ee; k += stride) {
        PairI32 pr = ee_list[k];
        int ea = pr.a, eb = pr.b;
        float4 alo, ahi, blo, bhi;
        ld_aabb6_ro(S.c_e, ea, alo, ahi);
        ld_aabb6_ro(S.c_e, eb, blo, bhi);
        if (!aabb6_overlap(alo, ahi, blo, bhi)) continue;
        int a0 = __ldg(S.edges + 2*ea), a1 = __ldg(S.edges + 2*ea + 1);
        int b0 = __ldg(S.edges + 2*eb), b1 = __ldg(S.edges + 2*eb + 1);
        Vec3 da0 = ld_vec3_ro(S.dat_disp, a0), da1 = ld_vec3_ro(S.dat_disp, a1);
        Vec3 db0 = ld_vec3_ro(S.dat_disp, b0), db1 = ld_vec3_ro(S.dat_disp, b1);
        if (length_sq(da0) == 0.0f && length_sq(da1) == 0.0f && length_sq(db0) == 0.0f && length_sq(db1) == 0.0f) continue;
        Vec3 pa0 = ld_vec3_ro(orig, a0), pa1 = ld_vec3_ro(orig, a1), pb0 = ld_vec3_ro(orig, b0), pb1 = ld_vec3_ro(orig, b1);
        Vec3 n, pl; float eps;
        if (ee_division_plane(pa0, da0, pa1, da1, pb0, db0, pb1, db1, n, pl, eps)) {
            atomicMinPosFloat(&S.fractions[a0], plane_truncation_t(pa0, da0, n, pl, S.dat_gamma, eps));
            atomicMinPosFloat(&S.fractions[a1], plane_truncation_t(pa1, da1, n, pl, S.dat_gamma, eps));
            atomicMinPosFloat(&S.fractions[b0], plane_truncation_t(pb0, db0, -n, pl, S.dat_gamma, eps));
            atomicMinPosFloat(&S.fractions[b1], plane_truncation_t(pb1, db1, -n, pl, S.dat_gamma, eps));
        }
    }
}

__global__ __launch_bounds__(256, 4)
void dat_apply_kernel(
    EngineState S, const Vec3* orig, Vec3* out, int two_level, int write_prev_post_pred
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int lo = 0, li = 0;
    if (i < S.V) {
        float outer_ref_r = S.dat_radius * (1.0f - 1.0e-6f);
        Vec3 p0 = ld_vec3(orig, i);
        Vec3 dir = ld_vec3(S.dat_disp, i) * S.fractions[i];
        Vec3 oref = ld_vec3(S.outer_ref, i);
        float bo = ball_budget(p0, dir, oref, S.dat_radius);
        Vec3 p;
        if (two_level) {
            float rv = S.r_v[i];
            Vec3 sref = ld_vec3(S.sub_ref, i);
            float bi = ball_budget(p0, dir, sref, rv);
            float b = fminf(bo, bi);
            p = p0 + dir * b;
            if (bo < 1.0f || length(p - oref) >= outer_ref_r) lo = 1;
            else if (bi < 1.0f || length(p - sref) >= rv * (1.0f - 1.0e-6f)) li = 1;
        } else {
            p = p0 + dir * bo;
            if (bo < 1.0f || length(p - oref) >= outer_ref_r) lo = 1;
        }
        st_vec3(out, i, p);
        if (write_prev_post_pred) st_vec3(S.prev_post_pred, i, p);
    }
    if (__any_sync(0xFFFFFFFF, lo != 0) && (threadIdx.x & 31) == 0) atomicOr(&S.flags[0], 1);
    if (__any_sync(0xFFFFFFFF, li != 0) && (threadIdx.x & 31) == 0) atomicOr(&S.flags[1], 1);
}

__global__ void set_refresh_switch_kernel(EngineState S, cudaGraphConditionalHandle h_sw) {
    unsigned int val = (S.flags[0] != 0) ? 0u : ((S.flags[1] != 0) ? 1u : 2u);
    cudaGraphSetConditional(h_sw, val);
}

__global__ void iter_post_dat_cond_kernel(
    EngineState S,
    const StepRuntime* rt,
    cudaGraphConditionalHandle h_sw,
    cudaGraphConditionalHandle h_iter_while
) {
    int done_iters = S.lbfgs_si[0]; // already incremented to k+1
    bool stop = (done_iters >= rt->max_iters) ||
                (rt->early_exit_tol > 0.0f && done_iters >= 2 && (0.5f * S.lbfgs_coeffs[14]) < rt->early_exit_tol);
    cudaGraphSetConditional(h_iter_while, stop ? 0u : 1u);

    // If stopping on final iter, skip inner narrowband refresh (flags[1]) — next substep's predictor handles it!
    unsigned int sw = (S.flags[0] != 0) ? 0u : ((!stop && S.flags[1] != 0) ? 1u : 2u);
    cudaGraphSetConditional(h_sw, sw);
}

// =========================================================================
// 3-Stream High-Occupancy Gradient + 3x3 Block-Diagonal Hessian Kernels
// =========================================================================

__device__ __forceinline__ void emit_contact_dev(
    const EngineState& S, const Vec3* x,
    const Vec3& sep, float dist_sq,
    int id0, int id1, int id2, int id3,
    float w0, float w1, float w2, float w3
) {
    float dist = sqrtf(dist_sq);
    float r = S.cloth_radius;
    float rH = r * 1.05f;
    if (!isfinite(dist) || dist >= rH || dist <= 0.0f) return;
    Vec3 n = sep * (1.0f / dist);
    Vec3 rel = (ld_vec3_ro(x, id0) - ld_vec3_ro(S.pos, id0)) * w0
             + (ld_vec3_ro(x, id1) - ld_vec3_ro(S.pos, id1)) * w1
             + (ld_vec3_ro(x, id2) - ld_vec3_ro(S.pos, id2)) * w2
             + (ld_vec3_ro(x, id3) - ld_vec3_ro(S.pos, id3)) * w3;
    // Continuous 5% proximity Hessian shell (exact energy/gradient stays strictly d < r)
    float pad = fminf(rH - r, 0.5f * length(rel));
    float pen_eff = (r + pad) - dist;
    if (dist >= r && pen_eff <= 0.005f * r) return;

    float kn = 2.0f * S.cloth_stiffness * (pen_eff / r);
    Sym3 hc(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
    if (dist < r) {
        float load;
        contact_potential(dist, r, S.cloth_stiffness, load);
        Vec3 sgrad = friction_grad(rel, n, S.cloth_friction * load, S.fric_eps);
        Vec3 force = sgrad - n * load;
        hc = friction_hessian(rel, n, S.cloth_friction * load, S.fric_eps);
        atomicAddVec3(S.grad, id0, force * w0);
        atomicAddVec3(S.grad, id1, force * w1);
        atomicAddVec3(S.grad, id2, force * w2);
        atomicAddVec3(S.grad, id3, force * w3);
    }
    hc.add_outer(n, kn);
    atomicAddSym3(S.hdiag, id0, hc, w0 * w0);
    atomicAddSym3(S.hdiag, id1, hc, w1 * w1);
    atomicAddSym3(S.hdiag, id2, hc, w2 * w2);
    atomicAddSym3(S.hdiag, id3, hc, w3 * w3);
}

__global__ __launch_bounds__(256, 4)
void vertex_grad_hdiag_kernel(EngineState S) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) S.counters[4] += 1; // total_iters
    if (i >= S.V) return;

    Vec3 xi = ld_vec3(S.cand, i);
    float m = S.mass[i];
    float m_dt2 = m * S.inv_dt2;
    Vec3 tot = (xi - ld_vec3(S.inertial, i)) * m_dt2;
    tot.y += S.gravity * m;
    float bh = m_dt2 + S.static_h[i];
    Sym3 H(bh, bh, bh, 0.0f, 0.0f, 0.0f);

    for (int c = 0; c < S.n_body_comps; ++c) {
        int slot = i * S.n_body_comps + c;
        Vec3 n = ld_vec3(S.body_norm, slot);
        float gap = dot(xi - ld_vec3(S.body_pt, slot), n);
        float load;
        contact_potential(gap, S.body_radius, S.body_stiffness, load);
        if (load > 0.0f) {
            tot -= n * load;
            Vec3 rel = xi - ld_vec3(S.pos, i) - ld_vec3(S.body_disp, slot);
            tot += friction_grad(rel, n, S.body_friction * load, S.fric_eps);
            float pen = fmaxf(S.body_radius - gap, 0.0f);
            float kn = 2.0f * S.body_stiffness * (pen / S.body_radius);
            H.add_outer(n, kn);
            H.add_sym(friction_hessian(rel, n, S.body_friction * load, S.fric_eps));
        }
    }
    st_vec3(S.grad, i, tot);
    st_sym3(S.hdiag, i, H);
}

__global__ __launch_bounds__(256, 4)
void build_contact_aabbs_kernel(EngineState S) {
    if (S.cloth_stiffness <= 0.0f) return;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float rad = S.cloth_radius * 1.05f;
    if (idx < S.F) {
        if (S.sub_counts[2] > 0) {
            Vec3 a = ld_vec3(S.cand, S.faces[3*idx]);
            Vec3 b = ld_vec3(S.cand, S.faces[3*idx+1]);
            Vec3 c = ld_vec3(S.cand, S.faces[3*idx+2]);
            Vec3 lo = vmin(a, vmin(b, c)), hi = vmax(a, vmax(b, c));
            st_aabb6(S.c_f, idx, lo.x - rad, lo.y - rad, lo.z - rad, 0.0f, hi.x + rad, hi.y + rad, hi.z + rad);
        }
    } else {
        int e = idx - S.F;
        if (e < S.E && S.sub_counts[3] > 0) {
            float hrad = 0.5f * rad;
            Vec3 a = ld_vec3(S.cand, S.edges[2*e]);
            Vec3 b = ld_vec3(S.cand, S.edges[2*e+1]);
            Vec3 lo = vmin(a, b), hi = vmax(a, b);
            st_aabb6(S.c_e, e, lo.x - hrad, lo.y - hrad, lo.z - hrad, 0.0f, hi.x + hrad, hi.y + hrad, hi.z + hrad);
        }
    }
}

__global__ __launch_bounds__(256, 4)
void cloth_elastic_grad_kernel(EngineState S, int fblk, int hblk) {
    int blk = blockIdx.x;
    if (blk < fblk) {
        int f = blk * 256 + threadIdx.x;
        if (f >= S.F) return;
        int i0 = __ldg(S.faces + 3*f), i1 = __ldg(S.faces + 3*f + 1), i2 = __ldg(S.faces + 3*f + 2);
        Vec3 p0 = ld_vec3_ro(S.cand, i0), p1 = ld_vec3_ro(S.cand, i1), p2 = ld_vec3_ro(S.cand, i2);
        Vec3 a = p1 - p0, b = p2 - p0;
        float d00 = __ldg(S.dm_inv + 4*f), d01 = __ldg(S.dm_inv + 4*f + 1);
        float d10 = __ldg(S.dm_inv + 4*f + 2), d11 = __ldg(S.dm_inv + 4*f + 3);
        Vec3 f0 = a * d00 + b * d10;
        Vec3 f1 = a * d01 + b * d11;
        Vec3 cr = cross(f0, f1);
        float det = dot(cr, cr);
        float ratio = sqrtf(fmaxf(det, 1e-20f));
        float deriv = (det < 1e-20f) ? S.slope : ((S.bulk * (ratio - 1.0f) - S.mu) / (2.0f * ratio));
        float af = __ldg(S.face_area + f);
        Vec3 P0 = (f0 * S.mu + cross(f1, cr) * (2.0f * deriv)) * af;
        Vec3 P1 = (f1 * S.mu + cross(cr, f0) * (2.0f * deriv)) * af;
        Vec3 g1 = P0 * d00 + P1 * d01;
        Vec3 g2 = P0 * d10 + P1 * d11;
        atomicAddVec3(S.grad, i0, -(g1 + g2));
        atomicAddVec3(S.grad, i1, g1);
        atomicAddVec3(S.grad, i2, g2);
        if (ratio > 2.0f) {
            float ex = af * S.bulk * (ratio - 1.5f);
            float w1 = d00*d00 + d01*d01, w2 = d10*d10 + d11*d11;
            float w0 = (d00+d10)*(d00+d10) + (d01+d11)*(d01+d11);
            float* h0 = S.hdiag + i0 * 6; atomicAdd(h0, ex*w0); atomicAdd(h0+1, ex*w0); atomicAdd(h0+2, ex*w0);
            float* h1 = S.hdiag + i1 * 6; atomicAdd(h1, ex*w1); atomicAdd(h1+1, ex*w1); atomicAdd(h1+2, ex*w1);
            float* h2 = S.hdiag + i2 * 6; atomicAdd(h2, ex*w2); atomicAdd(h2+1, ex*w2); atomicAdd(h2+2, ex*w2);
        }
    } else if (blk < fblk + hblk) {
        int h = (blk - fblk) * 256 + threadIdx.x;
        if (h >= S.H) return;
        int i0 = __ldg(S.hinges + 4*h), i1 = __ldg(S.hinges + 4*h + 1);
        int i2 = __ldg(S.hinges + 4*h + 2), i3 = __ldg(S.hinges + 4*h + 3);
        Vec3 x0 = ld_vec3_ro(S.cand, i0), x1 = ld_vec3_ro(S.cand, i1);
        Vec3 x2 = ld_vec3_ro(S.cand, i2), x3 = ld_vec3_ro(S.cand, i3);
        Vec3 a = x2 - x0, b = x3 - x0, c = x3 - x1, d = x2 - x1, e = x3 - x2;
        Vec3 f1 = cross(a, b), f2 = cross(c, d);
        float al = length(f1), bl = length(f2), el = length(e);
        if (al < 1e-6f || bl < 1e-6f || el < 1e-6f) return;
        float ial = 1.0f / al, ibl = 1.0f / bl, iel = 1.0f / el;
        Vec3 n1 = f1 * ial, n2 = f2 * ibl, t = e * iel;
        Vec3 cr = cross(n1, n2);
        float cos_a = dot(n1, n2), sin_a = dot(t, cr);
        float ang = fast_atan2f(sin_a, cos_a);
        float sc = __ldg(S.bend_weight + h) * ang / fmaxf(cos_a * cos_a + sin_a * sin_a, 1e-30f);
        float dc = -sin_a * sc, ds = cos_a * sc;
        Vec3 r1 = n2 * dc + cross(n2, t) * ds;
        Vec3 g1 = (r1 - n1 * dot(n1, r1)) * ial;
        Vec3 r2 = n1 * dc + cross(t, n1) * ds;
        Vec3 g2 = (r2 - n2 * dot(n2, r2)) * ibl;
        Vec3 re = cr * ds;
        Vec3 ge = (re - t * dot(t, re)) * iel;
        Vec3 ga = cross(b, g1), gb = cross(g1, a), gc = cross(d, g2), gd = cross(g2, c);
        atomicAddVec3(S.grad, i0, -(ga + gb));
        atomicAddVec3(S.grad, i1, -(gc + gd));
        atomicAddVec3(S.grad, i2, ga + gd - ge);
        atomicAddVec3(S.grad, i3, gb + gc + ge);
    } else {
        int i = (blk - fblk - hblk) * 256 + threadIdx.x;
        if (i < S.n_stitches) {
            int i0 = S.stitch_idx[3*i], i1 = S.stitch_idx[3*i+1], i2 = S.stitch_idx[3*i+2];
            float r = S.stitch_ratio[i];
            Vec3 target = ld_vec3(S.cand, i1) * (1.0f - r) + ld_vec3(S.cand, i2) * r;
            Vec3 g = (ld_vec3(S.cand, i0) - target) * S.stitch_stiffness;
            atomicAddVec3(S.grad, i0, g);
            atomicAddVec3(S.grad, i1, g * (r - 1.0f));
            atomicAddVec3(S.grad, i2, g * (-r));
        }
        if (i < S.n_attach && S.attach_targets != nullptr) {
            int aid = S.attach_ids[i];
            Vec3 g = (ld_vec3(S.cand, aid) - ld_vec3(S.attach_targets, i)) * S.attach_stiffness;
            atomicAddVec3(S.grad, aid, g);
        }
    }
}

__global__ __launch_bounds__(256, 4)
void tet_grad_hdiag_kernel(EngineState S) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= S.n_tets) return;
    int i = __ldg(S.tets + 4*t);
    int j = __ldg(S.tets + 4*t + 1);
    int k = __ldg(S.tets + 4*t + 2);
    int l = __ldg(S.tets + 4*t + 3);
    Vec3 xi = ld_vec3_ro(S.cand, i);
    Vec3 ds0 = ld_vec3_ro(S.cand, j) - xi;
    Vec3 ds1 = ld_vec3_ro(S.cand, k) - xi;
    Vec3 ds2 = ld_vec3_ro(S.cand, l) - xi;

    const float* d = S.tet_dm_inv + 9*t;
    float d00 = __ldg(d+0), d01 = __ldg(d+1), d02 = __ldg(d+2);
    float d10 = __ldg(d+3), d11 = __ldg(d+4), d12 = __ldg(d+5);
    float d20 = __ldg(d+6), d21 = __ldg(d+7), d22 = __ldg(d+8);

    // F = Ds * Dm^{-1} (columns f0, f1, f2)
    Vec3 f0 = ds0 * d00 + ds1 * d10 + ds2 * d20;
    Vec3 f1 = ds0 * d01 + ds1 * d11 + ds2 * d21;
    Vec3 f2 = ds0 * d02 + ds1 * d12 + ds2 * d22;

    Vec3 c0 = cross(f1, f2);
    Vec3 c1 = cross(f2, f0);
    Vec3 c2 = cross(f0, f1);

    float mu = S.tet_mu, lam = S.tet_lam;
    float J = dot(f0, c0);
    float pressure = lam * (J - 1.0f - mu / lam);
    float vt = __ldg(S.tet_vol + t);
    Vec3 p0 = (f0 * mu + c0 * pressure) * vt;
    Vec3 p1 = (f1 * mu + c1 * pressure) * vt;
    Vec3 p2 = (f2 * mu + c2 * pressure) * vt;

    // H = vt * P * Dm^{-T} (columns gj, gk, gl)
    Vec3 gj = p0 * d00 + p1 * d01 + p2 * d02;
    Vec3 gk = p0 * d10 + p1 * d11 + p2 * d12;
    Vec3 gl = p0 * d20 + p1 * d21 + p2 * d22;
    atomicAddVec3(S.grad, i, -(gj + gk + gl));
    atomicAddVec3(S.grad, j, gj);
    atomicAddVec3(S.grad, k, gk);
    atomicAddVec3(S.grad, l, gl);

    // Volumetric rank-1 SPD Hessian: vlam * (v_a (x) v_a) (isotropic shear mu*||w_a||^2 is pre-folded in static_h!)
    Vec3 vj = c0 * d00 + c1 * d01 + c2 * d02;
    Vec3 vk = c0 * d10 + c1 * d11 + c2 * d12;
    Vec3 vl = c0 * d20 + c1 * d21 + c2 * d22;
    Vec3 vi = -(vj + vk + vl);
    float vscale = S.vol_h_scale + (1.0f - S.vol_h_scale) * fminf(fabsf(J - 1.0f) * 2.0f, 1.0f);
    float vlam = vt * lam * vscale;
    auto add_rank1 = [&](int vid, const Vec3& v) {
        Sym3 h(v.x * v.x, v.y * v.y, v.z * v.z, v.x * v.y, v.x * v.z, v.y * v.z);
        atomicAddSym3(S.hdiag, vid, h, vlam);
    };
    add_rank1(i, vi);
    add_rank1(j, vj);
    add_rank1(k, vk);
    add_rank1(l, vl);
}

__global__ __launch_bounds__(256, 4)
void stitch_attach_grad_kernel(EngineState S) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < S.n_stitches) {
        int i0 = S.stitch_idx[3*i], i1 = S.stitch_idx[3*i+1], i2 = S.stitch_idx[3*i+2];
        float r = S.stitch_ratio[i];
        Vec3 target = ld_vec3(S.cand, i1) * (1.0f - r) + ld_vec3(S.cand, i2) * r;
        Vec3 g = (ld_vec3(S.cand, i0) - target) * S.stitch_stiffness;
        atomicAddVec3(S.grad, i0, g);
        atomicAddVec3(S.grad, i1, g * (r - 1.0f));
        atomicAddVec3(S.grad, i2, g * (-r));
    }
    if (i < S.n_attach && S.attach_targets != nullptr) {
        int vid = S.attach_ids[i];
        Vec3 g = (ld_vec3(S.cand, vid) - ld_vec3(S.attach_targets, i)) * S.attach_stiffness;
        atomicAddVec3(S.grad, vid, g);
    }
}

__global__ __launch_bounds__(256, 4)
void cloth_vt_grad_kernel(EngineState S) {
    if (S.cloth_stiffness <= 0.0f) return;
    int n_gvt = S.sub_counts[2];
    if (n_gvt <= 0) return;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float rH = S.cloth_radius * 1.05f;
    float r2 = rH * rH;
    for (int k = tid; k < n_gvt; k += stride) {
        PairI32 pr = S.grad_vt[k];
        int v = pr.a, f = pr.b;
        Vec3 p = ld_vec3_ro(S.cand, v);
        float4 flo, fhi;
        ld_aabb6_ro(S.c_f, f, flo, fhi);
        if (!aabb6_contains(flo, fhi, p)) continue;
        int i0 = __ldg(S.faces + 3*f), i1 = __ldg(S.faces + 3*f + 1), i2 = __ldg(S.faces + 3*f + 2);
        Vec3 bary;
        Vec3 cl = triangle_closest_point(ld_vec3_ro(S.cand, i0), ld_vec3_ro(S.cand, i1), ld_vec3_ro(S.cand, i2), p, bary);
        Vec3 sep = p - cl;
        float d2 = length_sq(sep);
        if (d2 < r2 && d2 > 0.0f) {
            emit_contact_dev(S, S.cand, sep, d2, v, i0, i1, i2, 1.0f, -bary.x, -bary.y, -bary.z);
        }
    }
}

__global__ __launch_bounds__(256, 4)
void cloth_ee_grad_kernel(EngineState S) {
    if (S.cloth_stiffness <= 0.0f) return;
    int n_gee = S.sub_counts[3];
    if (n_gee <= 0) return;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float rH = S.cloth_radius * 1.05f;
    float r2 = rH * rH;
    for (int k = tid; k < n_gee; k += stride) {
        PairI32 pr = S.grad_ee[k];
        int ea = pr.a, eb = pr.b;
        float4 alo, ahi, blo, bhi;
        ld_aabb6_ro(S.c_e, ea, alo, ahi);
        ld_aabb6_ro(S.c_e, eb, blo, bhi);
        if (!aabb6_overlap(alo, ahi, blo, bhi)) continue;
        int a0 = __ldg(S.edges + 2*ea), a1 = __ldg(S.edges + 2*ea + 1);
        int b0 = __ldg(S.edges + 2*eb), b1 = __ldg(S.edges + 2*eb + 1);
        Vec3 pa0 = ld_vec3_ro(S.cand, a0), pa1 = ld_vec3_ro(S.cand, a1);
        Vec3 pb0 = ld_vec3_ro(S.cand, b0), pb1 = ld_vec3_ro(S.cand, b1);
        float s, t;
        closest_point_edge_edge(pa0, pa1, pb0, pb1, S.edge_eps, s, t);
        Vec3 sep = (pa0 + (pa1 - pa0) * s) - (pb0 + (pb1 - pb0) * t);
        float d2 = length_sq(sep);
        if (d2 < r2 && d2 > 0.0f) {
            emit_contact_dev(S, S.cand, sep, d2, a0, a1, b0, b1, 1.0f - s, s, t - 1.0f, -t);
        }
    }
}

// =========================================================================
// Two-Level Additive SPD Preconditioned L-BFGS (M = 6) via Static S^2 CSR
//   M^{-1} = c0 * P^{-1} + c1 * S^2 * (S^2 P)^{-1} * S^2
//   s2_entries: 8B coalesced {col: int32, w: f32} (safe for V > 65,535!)
//   inv_gtil:   64B cache line [gTil(3), 0, P^{-1}(6), (S^2 P)^{-1}(6)]
//   hist_prev:  contiguous [x_prev, g_prev, g_til_prev] per vert
//   hist_slots: contiguous [s, y, y_til] per (slot, vert)
// =========================================================================

__device__ __forceinline__ Vec3 tl_smooth2_vec_at(const EngineState& S, const Vec3* in, int i) {
    int beg = __ldg(S.s2_off + i);
    int end = __ldg(S.s2_off + i + 1);
    const uint2* ent = reinterpret_cast<const uint2*>(S.s2_entries);
    Vec3 acc(0.0f);
    for (int k = beg; k < end; ++k) {
        uint2 raw = __ldg(ent + k);
        acc += ld_vec3_ro(in, (int)raw.x) * __uint_as_float(raw.y);
    }
    return acc;
}

__device__ __forceinline__ void st_inv_gtil(InvGTil* dst, int i, const Vec3& gt, const Sym3& inv, const Sym3& inv_til) {
    float4* p = reinterpret_cast<float4*>(dst + i);
    p[0] = make_float4(gt.x, gt.y, gt.z, 0.0f);
    p[1] = make_float4(inv.h00, inv.h11, inv.h22, inv.h01);
    p[2] = make_float4(inv.h02, inv.h12, inv_til.h00, inv_til.h11);
    p[3] = make_float4(inv_til.h22, inv_til.h01, inv_til.h02, inv_til.h12);
}

__device__ __forceinline__ void ld_inv_gtil_ro(const InvGTil* src, int i, Vec3& gt, Sym3& inv, Sym3& inv_til) {
    const float4* p = reinterpret_cast<const float4*>(src + i);
    float4 f0 = __ldg(p + 0);
    float4 f1 = __ldg(p + 1);
    float4 f2 = __ldg(p + 2);
    float4 f3 = __ldg(p + 3);
    gt = {f0.x, f0.y, f0.z};
    inv = {f1.x, f1.y, f1.z, f1.w, f2.x, f2.y};
    inv_til = {f2.z, f2.w, f3.x, f3.y, f3.z, f3.w};
}

// Fused S^2(g, P) + pre-invert P^{-1} & (S^2 P)^{-1} + 58-dot L-BFGS reduce!
// On iter 0 (lbfgs_si[0] == 0): computes & stores InvGTil[i] then returns immediately.
__global__ __launch_bounds__(256, 4)
void cblbfgs_smooth2_reduce_kernel(EngineState S) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int iter0 = (S.lbfgs_si[0] == 0) ? 1 : 0;
    const bool active = (i < S.V && S.pinned[i] == 0);

    Vec3 gi(0.0f), gti(0.0f);
    Sym3 hi(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
    Sym3 inv(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
    Sym3 inv_til(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);

    if (active) {
        Sym3 hti(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
        int beg = __ldg(S.s2_off + i);
        int end = __ldg(S.s2_off + i + 1);
        const uint2* ent = reinterpret_cast<const uint2*>(S.s2_entries);
        for (int k = beg; k < end; ++k) {
            uint2 raw = __ldg(ent + k);
            int col = (int)raw.x;
            float w = __uint_as_float(raw.y);
            gti += ld_vec3_ro(S.grad, col) * w;
            Sym3 hj = ld_sym3(S.hdiag, col);
            hti.h00 += hj.h00 * w; hti.h11 += hj.h11 * w; hti.h22 += hj.h22 * w;
            hti.h01 += hj.h01 * w; hti.h02 += hj.h02 * w; hti.h12 += hj.h12 * w;
        }
        gi = ld_vec3_ro(S.grad, i);
        hi = ld_sym3(S.hdiag, i);
        inv_sym3(hi, inv);
        inv_sym3(hti, inv_til);
        st_inv_gtil(S.inv_gtil, i, gti, inv, inv_til);
    }

    if (iter0) return;

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5; // 0..7
    const int count = S.lbfgs_si[1];
    const float c0 = S.tl_c0;
    const float c1 = S.tl_c1;

    __shared__ float smem[8][64];
    if (threadIdx.x < 58) {
        #pragma unroll
        for (int w = 0; w < 8; ++w) smem[w][threadIdx.x] = 0.0f;
    }
    __syncthreads();

    Vec3 sn(0.0f), gp(0.0f), yn(0.0f), ytn(0.0f);
    Vec3 pg(0.0f), pgt(0.0f), ms(0.0f), pyn(0.0f), pytn(0.0f);
    if (active) {
        Vec3 xi = ld_vec3_ro(S.cand, i);
        const Vec3* prev = S.hist_prev + i * 3;
        sn = xi - ld_vec3_ro(prev, 0);
        gp = ld_vec3_ro(prev, 1);
        yn = gi - gp;
        ytn = gti - ld_vec3_ro(prev, 2);
        pg = mul_sym3(inv, gi);
        pgt = mul_sym3(inv_til, gti);
        ms = mul_sym3(hi, sn);
        pyn = mul_sym3(inv, yn);
        pytn = mul_sym3(inv_til, ytn);
    }

    float w0 = warp_sum_f(dot(sn, yn));
    float w1 = warp_sum_f(dot(sn, ms));
    float w2 = warp_sum_f(c0 * dot(yn, pyn) + c1 * dot(ytn, pytn));
    float w3 = warp_sum_f(dot(gi, sn));
    float w4 = warp_sum_f(dot(gp, sn));
    float w5 = warp_sum_f(c0 * dot(gi, pg) + c1 * dot(gti, pgt));
    float w6 = warp_sum_f(c0 * dot(yn, pg) + c1 * dot(ytn, pgt));
    if (lane == 0) {
        smem[wid][0] = w0; smem[wid][1] = w1; smem[wid][2] = w2;
        smem[wid][3] = w3; smem[wid][4] = w4; smem[wid][5] = w5; smem[wid][6] = w6;
    }

    for (int a = 0; a < count; ++a) {
        const Vec3* sa_ptr = S.hist_slots + (a * S.V + i) * 3;
        Vec3 sa = active ? ld_vec3_ro(sa_ptr, 0) : Vec3(0.0f);
        Vec3 ya = active ? ld_vec3_ro(sa_ptr, 1) : Vec3(0.0f);
        Vec3 yta = active ? ld_vec3_ro(sa_ptr, 2) : Vec3(0.0f);
        Vec3 pya = active ? mul_sym3(inv, ya) : Vec3(0.0f);
        Vec3 pyta = active ? mul_sym3(inv_til, yta) : Vec3(0.0f);
        float r0 = warp_sum_f(dot(sa, yn));
        float r1 = warp_sum_f(dot(sn, ya));
        float r2 = warp_sum_f(c0 * dot(ya, pyn) + c1 * dot(yta, pytn));
        float r3 = warp_sum_f(dot(sa, gi));
        float r4 = warp_sum_f(c0 * dot(ya, pg) + c1 * dot(yta, pgt));
        if (lane == 0) {
            smem[wid][7 + a] = r0;
            smem[wid][13 + a] = r1;
            smem[wid][19 + a] = r2;
            smem[wid][25 + a] = r3;
            smem[wid][31 + a] = r4;
        }
        for (int b = 0; b <= a; ++b) {
            const Vec3* sb_ptr = S.hist_slots + (b * S.V + i) * 3;
            Vec3 yb = (b == a) ? ya : (active ? ld_vec3_ro(sb_ptr, 1) : Vec3(0.0f));
            Vec3 ytb = (b == a) ? yta : (active ? ld_vec3_ro(sb_ptr, 2) : Vec3(0.0f));
            float r5 = warp_sum_f(c0 * dot(yb, pya) + c1 * dot(ytb, pyta));
            if (lane == 0) smem[wid][upper_tri_idx(b, a)] = r5;
        }
    }

    __syncthreads();
    if (threadIdx.x < 58) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += smem[w][threadIdx.x];
        S.lbfgs_partials[blockIdx.x * 64 + threadIdx.x] = s;
    }
}

__global__ __launch_bounds__(256)
void cblbfgs_finish_solve_kernel(EngineState S) {
    __shared__ int s_iter_in_step;
    if (threadIdx.x == 0) s_iter_in_step = S.lbfgs_si[0];
    __syncthreads();
    int iter_in_step = s_iter_in_step;
    if (iter_in_step == 0) {
        if (threadIdx.x == 0) {
            S.lbfgs_si[0] = 1;
            S.lbfgs_si[1] = 0;
            S.lbfgs_si[8] = -1;
            S.lbfgs_sf[0] = 1.0f;
            #pragma unroll
            for (int j = 0; j < 12; ++j) S.lbfgs_coeffs[j] = 0.0f;
            S.lbfgs_coeffs[12] = S.alpha0;
            S.lbfgs_coeffs[13] = -1.0f;
            S.lbfgs_coeffs[14] = 1e30f;
        }
        return;
    }

    // 4 threads cooperate per slot (0..57) -> 4x faster coalesced reduction!
    __shared__ float psmem[4][64];
    __shared__ float wf[64];
    int slot = threadIdx.x & 63;
    int grp = threadIdx.x >> 6; // 0..3
    float s = 0.0f;
    if (slot < 58) {
        int nb = S.n_lbfgs_blocks;
        for (int b = grp; b < nb; b += 4) {
            s += __ldg(S.lbfgs_partials + b * 64 + slot);
        }
    }
    psmem[grp][slot] = s;
    __syncthreads();
    if (threadIdx.x < 58) {
        wf[threadIdx.x] = psmem[0][threadIdx.x] + psmem[1][threadIdx.x] + psmem[2][threadIdx.x] + psmem[3][threadIdx.x];
    }
    __syncthreads();

    if (threadIdx.x != 0) return;

    #pragma unroll
    for (int j = 0; j < 12; ++j) S.lbfgs_coeffs[j] = 0.0f;

    float sy_new = wf[0];
    float sMs_new = wf[1];
    float yPy_new = wf[2];
    float gs_new = wf[3];
    float gprev_s_new = wf[4];
    float gPg = wf[5];
    float ynew_Pg = wf[6];
    S.lbfgs_coeffs[14] = gPg;

    float step_scale = S.lbfgs_sf[0];
    int write_slot = -1;
    int cnt = S.lbfgs_si[1];

    bool non_finite = !isfinite(sy_new) || !isfinite(yPy_new) || !isfinite(gPg);
    bool severe_overshoot = (gprev_s_new < 0.0f) && (gs_new > S.clear_thresh * (-gprev_s_new));
    bool contact_kink = (yPy_new > 1e-24f) && (sy_new < 0.15f * yPy_new);
    if (non_finite || sy_new <= 0.0f || severe_overshoot || contact_kink) {
        cnt = 0;
        if (gprev_s_new < 0.0f && gs_new > 0.0f) {
            float opt = (-gprev_s_new) / fmaxf(gs_new - gprev_s_new, 1e-24f);
            step_scale = clampf(opt, 0.35f, 0.85f);
        } else if (contact_kink) {
            step_scale = clampf(step_scale * 0.75f, 0.4f, 0.85f);
        } else {
            step_scale = 0.5f;
        }
    } else {
        float denom = sqrtf(fmaxf(sMs_new * yPy_new, 0.0f));
        if (denom > 1e-24f && sy_new > 1e-4f * denom && sy_new >= 0.20f * yPy_new) {
            if (cnt < 6) {
                write_slot = cnt;
                S.lbfgs_si[2 + cnt] = write_slot;
                cnt += 1;
            } else {
                write_slot = S.lbfgs_si[2];
                for (int j = 0; j < 5; ++j) S.lbfgs_si[2 + j] = S.lbfgs_si[2 + j + 1];
                S.lbfgs_si[2 + 5] = write_slot;
            }
            for (int j = 0; j < 6; ++j) {
                S.lbfgs_sf[1 + j * 6 + write_slot] = wf[7 + j];
                S.lbfgs_sf[1 + write_slot * 6 + j] = wf[13 + j];
            }
            S.lbfgs_sf[1 + write_slot * 6 + write_slot] = sy_new;
            wf[25 + write_slot] = gs_new;
            wf[31 + write_slot] = ynew_Pg;
            for (int j = 0; j < 6; ++j) {
                int idx = upper_tri_idx(j, write_slot);
                wf[idx] = (j == write_slot) ? yPy_new : wf[19 + j];
            }
        }
        if (gprev_s_new < 0.0f && gs_new > 0.0f) {
            float opt = (-gprev_s_new) / fmaxf(gs_new - gprev_s_new, 1e-24f);
            step_scale = clampf(0.4f * step_scale + 0.6f * opt, 0.4f, 1.0f);
        } else {
            step_scale = fminf(1.0f, step_scale * 1.15f);
        }
    }

    S.lbfgs_si[0] = iter_in_step + 1;
    S.lbfgs_si[1] = cnt;
    S.lbfgs_si[8] = write_slot;
    S.lbfgs_sf[0] = step_scale;

    if (cnt == 0) {
        S.lbfgs_coeffs[12] = S.alpha0;
        S.lbfgs_coeffs[13] = -step_scale;
        return;
    }

    __shared__ float R[6][6], MY[6][6], uv[6], vv[6], dv[6], wv[6], csv[6];
    __shared__ int ord[6];
    for (int a = 0; a < cnt; ++a) ord[a] = S.lbfgs_si[2 + a];
    for (int a = 0; a < cnt; ++a) {
        int sa = ord[a];
        uv[a] = wf[25 + sa];
        vv[a] = wf[31 + sa];
        dv[a] = S.lbfgs_sf[1 + sa * 6 + sa];
        for (int b = 0; b < cnt; ++b) {
            int sb = ord[b];
            R[a][b] = (a <= b) ? S.lbfgs_sf[1 + sa * 6 + sb] : 0.0f;
            MY[a][b] = wf[upper_tri_idx(sa, sb)];
        }
    }
    int last = cnt - 1;
    float gamma = clampf(dv[last] / fmaxf(MY[last][last], 1e-24f), 0.1f, S.gamma_max);

    bool ok = true;
    for (int a = cnt - 1; a >= 0; --a) {
        float rhs = uv[a];
        for (int b = a + 1; b < cnt; ++b) rhs -= R[a][b] * wv[b];
        if (fabsf(R[a][a]) <= 1e-30f) { ok = false; wv[a] = 0.0f; }
        else wv[a] = rhs / R[a][a];
    }
    for (int a = 0; a < cnt; ++a) {
        float my_w = 0.0f;
        for (int b = 0; b < cnt; ++b) my_w += MY[a][b] * wv[b];
        float rhs = dv[a] * wv[a] + gamma * (my_w - vv[a]);
        for (int b = 0; b < a; ++b) rhs -= R[b][a] * csv[b];
        if (fabsf(R[a][a]) <= 1e-30f) { ok = false; csv[a] = 0.0f; }
        else csv[a] = rhs / R[a][a];
    }
    float v_dot_w = 0.0f, u_dot_cs = 0.0f, max_r = 0.0f;
    float inv_sq_gPg = rsqrtf(fmaxf(gPg, 1e-30f));
    for (int a = 0; a < cnt; ++a) {
        v_dot_w += vv[a] * wv[a];
        u_dot_cs += uv[a] * csv[a];
        float sq_d = sqrtf(fmaxf(dv[a], 1e-30f)) * inv_sq_gPg;
        max_r = fmaxf(max_r, fmaxf(fabsf(csv[a]) * sq_d, fabsf(wv[a]) * sq_d));
    }
    float gHg = gamma * (gPg - v_dot_w) + u_dot_cs;
    if (!ok || !isfinite(gHg) || gHg <= 0.05f * gPg || max_r > 8.0f) {
        S.lbfgs_si[1] = 0;
        S.lbfgs_si[8] = -1;
        S.lbfgs_coeffs[12] = S.alpha0;
        S.lbfgs_coeffs[13] = -step_scale;
    } else {
        for (int a = 0; a < cnt; ++a) {
            int sa = ord[a];
            S.lbfgs_coeffs[sa] = csv[a];
            S.lbfgs_coeffs[6 + sa] = -wv[a];
        }
        S.lbfgs_coeffs[12] = gamma;
        S.lbfgs_coeffs[13] = -step_scale;
    }
}

__global__ __launch_bounds__(256, 4)
void cblbfgs_tl_apply_pre_kernel(EngineState S, int use_dat) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (use_dat && i == 0) {
        S.flags[0] = 0;
        S.flags[1] = 0;
    }
    if (i >= S.V) return;

    int cnt = S.lbfgs_si[1];
    int write_slot = S.lbfgs_si[8];
    float gamma = S.lbfgs_coeffs[12];
    float neg_scale = S.lbfgs_coeffs[13];

    bool free_v = (S.pinned[i] == 0);
    Vec3 xi = ld_vec3_ro(S.cand, i);
    Vec3 gi(0.0f), gti(0.0f);
    Sym3 inv(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
    Sym3 inv_til(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
    if (free_v) {
        gi = ld_vec3_ro(S.grad, i);
        ld_inv_gtil_ro(S.inv_gtil, i, gti, inv, inv_til);
    }

    Vec3* prev = S.hist_prev + i * 3;
    if (write_slot >= 0) {
        Vec3 sn = free_v ? (xi - ld_vec3_ro(prev, 0)) : Vec3(0.0f);
        Vec3 yn = free_v ? (gi - ld_vec3_ro(prev, 1)) : Vec3(0.0f);
        Vec3 ytn = free_v ? (gti - ld_vec3_ro(prev, 2)) : Vec3(0.0f);
        Vec3* dst = S.hist_slots + (write_slot * S.V + i) * 3;
        st_vec3(dst, 0, sn);
        st_vec3(dst, 1, yn);
        st_vec3(dst, 2, ytn);
    }
    st_vec3(prev, 0, xi);
    st_vec3(prev, 1, gi);
    st_vec3(prev, 2, gti);

    Vec3 z_out(0.0f), loc_sc(0.0f);
    if (free_v) {
        Vec3 q = gi, q_til = gti, sc(0.0f);
        if (cnt > 0) {
            #pragma unroll
            for (int slot = 0; slot < 6; ++slot) {
                float cs = S.lbfgs_coeffs[slot];
                float cy = S.lbfgs_coeffs[6 + slot];
                if (cs != 0.0f || cy != 0.0f) {
                    const Vec3* sp = S.hist_slots + (slot * S.V + i) * 3;
                    sc += ld_vec3_ro(sp, 0) * cs;
                    q += ld_vec3_ro(sp, 1) * cy;
                    q_til += ld_vec3_ro(sp, 2) * cy;
                }
            }
        }
        z_out = mul_sym3(inv_til, q_til) * (S.tl_c1 * gamma * neg_scale);
        loc_sc = (mul_sym3(inv, q) * (S.tl_c0 * gamma) + sc) * neg_scale;
    }
    st_vec3(S.tl_buf_a, i, z_out);
    st_vec3(S.dat_disp, i, loc_sc);
}

__global__ __launch_bounds__(256, 4)
void tl_smooth2_post_nodat_kernel(
    EngineState S, const StepRuntime* rt, cudaGraphConditionalHandle h_iter_while
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) {
        int done_iters = S.lbfgs_si[0];
        bool stop = (done_iters >= rt->max_iters) ||
                    (rt->early_exit_tol > 0.0f && done_iters >= 2 && (0.5f * S.lbfgs_coeffs[14]) < rt->early_exit_tol);
        cudaGraphSetConditional(h_iter_while, stop ? 0u : 1u);
    }
    if (i >= S.V || S.pinned[i] != 0) return;
    Vec3 u = tl_smooth2_vec_at(S, S.tl_buf_a, i) + ld_vec3_ro(S.dat_disp, i);
    float mvd = S.max_vert_disp;
    if (mvd > 0.0f) {
        float u2 = length_sq(u);
        if (u2 > mvd * mvd) u *= (mvd * rsqrtf(u2));
    }
    Vec3 xi = ld_vec3_ro(S.cand, i);
    st_vec3(S.cand, i, xi + u);
}

__global__ __launch_bounds__(256, 4)
void tl_smooth2_post_dat_kernel(EngineState S) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= S.V) return;
    Vec3 u(0.0f);
    if (S.pinned[i] == 0) {
        u = tl_smooth2_vec_at(S, S.tl_buf_a, i) + ld_vec3_ro(S.dat_disp, i);
        float mvd = S.max_vert_disp;
        if (mvd > 0.0f) {
            float u2 = length_sq(u);
            if (u2 > mvd * mvd) u *= (mvd * rsqrtf(u2));
        }
    }
    st_vec3(S.dat_disp, i, u);
    S.fractions[i] = 1.0f;
    Vec3 xi = ld_vec3_ro(S.cand, i);
    Vec3 blo, bhi;
    dat_expand_box(xi, xi, length(u), blo, bhi);
    st_aabb6(S.c_v, i, blo.x, blo.y, blo.z, 0.0f, bhi.x, bhi.y, bhi.z);
}

// Helper kernels to pack/unpack contiguous float3 <-> alignas(16) Vec3 on GPU
__global__ void unpack_float3_to_vec3(int n, const float* src, Vec3* dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) st_vec3(dst, i, {src[3*i], src[3*i+1], src[3*i+2]});
}
__global__ void pack_vec3_to_float3(int n, const Vec3* src, float* dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        Vec3 v = ld_vec3(src, i);
        dst[3*i] = v.x; dst[3*i+1] = v.y; dst[3*i+2] = v.z;
    }
}
__global__ void fill_float_kernel(int n, float* dst, float val) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

// =========================================================================
// Composable CUDA 12.8 Graph Builder Helper (3-Stream Capture + Conditionals!)
// =========================================================================

struct GraphSeq {
    cudaGraph_t root;
    cudaGraph_t target;
    cudaStream_t sA, sB, sC;
    cudaEvent_t ev1, ev2, ev3, ev4;
    cudaGraphNode_t tail = nullptr;

    template <typename Fn>
    void capture(Fn&& fn) {
        CUDA_CHECK(cudaStreamBeginCapture(sA, cudaStreamCaptureModeThreadLocal));
        fn();
        cudaGraph_t seg = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(sA, &seg));
        cudaGraphNode_t node = nullptr;
        CUDA_CHECK(cudaGraphAddChildGraphNode(&node, target, tail ? &tail : nullptr, tail ? 1 : 0, seg));
        CUDA_CHECK(cudaGraphDestroy(seg));
        tail = node;
    }

    cudaGraphConditionalHandle make_handle(unsigned int def_val = 0) {
        cudaGraphConditionalHandle h{};
        CUDA_CHECK(cudaGraphConditionalHandleCreate(&h, root, def_val, cudaGraphCondAssignDefault));
        return h;
    }

    void add_if(cudaGraphConditionalHandle h, unsigned int size, cudaGraph_t* out_g) {
        cudaGraphNodeParams p{};
        p.type = cudaGraphNodeTypeConditional;
        p.conditional.handle = h;
        p.conditional.type = cudaGraphCondTypeIf;
        p.conditional.size = size;
        cudaGraphNode_t node = nullptr;
        CUDA_CHECK(cudaGraphAddNode(&node, target, tail ? &tail : nullptr, tail ? 1 : 0, &p));
        for (unsigned int k = 0; k < size; ++k) out_g[k] = p.conditional.phGraph_out[k];
        tail = node;
    }

    void add_switch(cudaGraphConditionalHandle h, unsigned int size, cudaGraph_t* out_g) {
        cudaGraphNodeParams p{};
        p.type = cudaGraphNodeTypeConditional;
        p.conditional.handle = h;
        p.conditional.type = cudaGraphCondTypeSwitch;
        p.conditional.size = size;
        cudaGraphNode_t node = nullptr;
        CUDA_CHECK(cudaGraphAddNode(&node, target, tail ? &tail : nullptr, tail ? 1 : 0, &p));
        for (unsigned int k = 0; k < size; ++k) out_g[k] = p.conditional.phGraph_out[k];
        tail = node;
    }

    void add_while(cudaGraphConditionalHandle h, cudaGraph_t* out_body,
                   const cudaGraphNode_t* extra_deps = nullptr, size_t n_extra = 0) {
        cudaGraphNodeParams p{};
        p.type = cudaGraphNodeTypeConditional;
        p.conditional.handle = h;
        p.conditional.type = cudaGraphCondTypeWhile;
        p.conditional.size = 1;
        cudaGraphNode_t deps[4];
        size_t nd = 0;
        if (tail) deps[nd++] = tail;
        for (size_t k = 0; k < n_extra; ++k) {
            if (extra_deps[k]) deps[nd++] = extra_deps[k];
        }
        cudaGraphNode_t node = nullptr;
        CUDA_CHECK(cudaGraphAddNode(&node, target, nd ? deps : nullptr, nd, &p));
        *out_body = p.conditional.phGraph_out[0];
        tail = node;
    }

    GraphSeq sub(cudaGraph_t child) const {
        return GraphSeq{root, child, sA, sB, sC, ev1, ev2, ev3, ev4, nullptr};
    }
};

// =========================================================================
// Host-Side CudaClothEngine Manager (v2: 3-Stream CUDA 12.8 Conditional Graph)
// =========================================================================

class CudaClothEngine {
public:
    EngineState S{};
    HashSlotScratch h_vt{}, h_ee{};
    int n_bverts = 0, total_bfaces = 0, total_bnodes = 0, max_comp_leaves = 0;
    int dyn_blocks = 264; // 4 blocks/SM x 66 SMs for dynamic pair loops
    int use_dat = 1;
    float early_exit_tol = 0.0f;

    cudaStream_t sA = nullptr, sB = nullptr, sC = nullptr;
    cudaEvent_t ev1 = nullptr, ev2 = nullptr, ev3 = nullptr, ev4 = nullptr;
    cudaGraph_t root_graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;

    StepRuntime* d_rt = nullptr;
    StepRuntime* h_rt_pinned = nullptr;

    // Device pointers for body BVH
    BodyCompDesc* d_bdescs = nullptr;
    int32_t* d_bfaces = nullptr;
    int32_t* d_beof = nullptr;
    BVHNode* d_bnodes = nullptr;
    int32_t* d_bparent = nullptr;
    int32_t* d_bleaves = nullptr;
    int32_t* d_bprim_ord = nullptr;
    int32_t* d_bcomp_verts = nullptr;
    int32_t* d_bvisited = nullptr;
    Vec3* d_body_curr = nullptr;
    Vec3* d_body_next = nullptr;
    Vec3* d_body_prev_built = nullptr;
    Vec3* d_bfnorm = nullptr;
    Vec3* d_bvnorm = nullptr;
    AABB6* d_bfbox = nullptr;
    float* d_comp_disp = nullptr;
    int32_t* d_any_moved = nullptr;
    Vec3* d_cloth_prev_bq = nullptr;
    float* d_body_safe = nullptr;
    Vec3* d_body_pt = nullptr;
    Vec3* d_body_disp = nullptr;
    Vec3* d_body_norm = nullptr;

    std::vector<void*> allocs;
    std::vector<float> h_static_h;
    std::vector<int32_t> h_faces;
    std::vector<int32_t> h_edges;
    std::vector<uint8_t> h_pinned;

    void build_and_upload_s2(const int32_t* tets, int n_tets) {
        int V = S.V;
        std::vector<std::vector<int32_t>> adj(V);
        auto add_edge = [&](int a, int b) {
            if (a == b || a < 0 || b < 0 || a >= V || b >= V) return;
            if (!h_pinned.empty() && (h_pinned[a] != 0 || h_pinned[b] != 0)) return;
            adj[a].push_back(b);
            adj[b].push_back(a);
        };
        for (size_t f = 0; f + 2 < h_faces.size(); f += 3) {
            add_edge(h_faces[f], h_faces[f + 1]);
            add_edge(h_faces[f + 1], h_faces[f + 2]);
            add_edge(h_faces[f + 2], h_faces[f]);
        }
        for (size_t e = 0; e + 1 < h_edges.size(); e += 2) {
            add_edge(h_edges[e], h_edges[e + 1]);
        }
        if (tets && n_tets > 0) {
            for (int t = 0; t < n_tets; ++t) {
                int i0 = tets[4*t], i1 = tets[4*t+1], i2 = tets[4*t+2], i3 = tets[4*t+3];
                add_edge(i0, i1); add_edge(i0, i2); add_edge(i0, i3);
                add_edge(i1, i2); add_edge(i1, i3); add_edge(i2, i3);
            }
        }
        // Build 1-ring symmetric smoother S: (S v)_i = v_i + sum_{j in N_free(i)} (w / max(di, dj)) (v_j - v_i)
        std::vector<int32_t> deg(V, 0);
        for (int i = 0; i < V; ++i) {
            auto& row = adj[i];
            std::sort(row.begin(), row.end());
            row.erase(std::unique(row.begin(), row.end()), row.end());
            deg[i] = (int32_t)row.size();
        }
        std::vector<int32_t> s1_off(V + 1, 0);
        std::vector<S2Entry> s1_ent;
        s1_ent.reserve((size_t)V * 10);
        float w = S.tl_w;
        for (int i = 0; i < V; ++i) {
            s1_off[i] = (int32_t)s1_ent.size();
            float di = (float)deg[i];
            float diag = 1.0f;
            if (w > 0.0f && (h_pinned.empty() || h_pinned[i] == 0)) {
                for (int32_t j : adj[i]) {
                    float cij = w / fmaxf(di, (float)deg[j]);
                    s1_ent.push_back({j, cij});
                    diag -= cij;
                }
            }
            s1_ent.push_back({i, diag});
        }
        s1_off[V] = (int32_t)s1_ent.size();

        // Pre-square S^2 into static CSR using O(nnz) timestamp accumulator (zero heap allocs/row!)
        std::vector<int32_t> s2_off(V + 1, 0);
        std::vector<S2Entry> s2_ent;
        s2_ent.reserve((size_t)V * 24);
        std::vector<int32_t> mark(V, -1);
        std::vector<float> acc(V, 0.0f);
        std::vector<int32_t> touched;
        touched.reserve(128);

        for (int i = 0; i < V; ++i) {
            s2_off[i] = (int32_t)s2_ent.size();
            touched.clear();
            for (int ka = s1_off[i]; ka < s1_off[i + 1]; ++ka) {
                int k = s1_ent[ka].col;
                float wik = s1_ent[ka].w;
                for (int kb = s1_off[k]; kb < s1_off[k + 1]; ++kb) {
                    int j = s1_ent[kb].col;
                    float prod = wik * s1_ent[kb].w;
                    if (mark[j] != i) {
                        mark[j] = i;
                        acc[j] = prod;
                        touched.push_back(j);
                    } else {
                        acc[j] += prod;
                    }
                }
            }
            std::sort(touched.begin(), touched.end());
            for (int32_t j : touched) {
                s2_ent.push_back({j, acc[j]});
            }
        }
        s2_off[V] = (int32_t)s2_ent.size();

        S.s2_off = d_upload(s2_off.data(), s2_off.size());
        S.s2_entries = d_upload(s2_ent.empty() ? nullptr : s2_ent.data(), std::max<size_t>(1, s2_ent.size()));
    }

    template <typename T>
    T* d_alloc(size_t count) {
        if (count == 0) count = 1;
        T* ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
        allocs.push_back(ptr);
        return ptr;
    }

    template <typename T>
    T* d_upload(const T* host, size_t count) {
        T* ptr = d_alloc<T>(count);
        if (count > 0 && host != nullptr) {
            CUDA_CHECK(cudaMemcpy(ptr, host, count * sizeof(T), cudaMemcpyHostToDevice));
        }
        return ptr;
    }

    void alloc_hash_slot(HashSlotScratch& h, int max_n) {
        h.cx = d_alloc<float>(max_n); h.cy = d_alloc<float>(max_n); h.cz = d_alloc<float>(max_n);
        h.uaabb = d_alloc<AABB6>(max_n);
        h.keys = d_alloc<int32_t>(max_n);
        h.cell_counts = d_alloc<int32_t>(HASH_CELLS);
        CUDA_CHECK(cudaMemset(h.cell_counts, 0, HASH_CELLS * sizeof(int32_t)));
        h.cell_offsets = d_alloc<int32_t>(HASH_CELLS + 1);
        h.cell_cursors = d_alloc<int32_t>(HASH_CELLS);
        h.block_sums = d_alloc<int32_t>(32);
        h.order = d_alloc<int32_t>(max_n);
        h.v0 = d_alloc<int32_t>(max_n); h.v1 = d_alloc<int32_t>(max_n); h.v2 = d_alloc<int32_t>(max_n);
        h.p0 = d_alloc<Vec3>(max_n); h.p1 = d_alloc<Vec3>(max_n); h.p2 = d_alloc<Vec3>(max_n);
        h.paabb = d_alloc<AABB6>(max_n);
        h.max_ext = d_alloc<int32_t>(1);
        h.inv_cell = d_alloc<float>(1);
    }

    void destroy() {
        if (sA) cudaStreamSynchronize(sA);
        if (graph_exec) { cudaGraphExecDestroy(graph_exec); graph_exec = nullptr; }
        if (root_graph) { cudaGraphDestroy(root_graph); root_graph = nullptr; }
        if (ev1) { cudaEventDestroy(ev1); ev1 = nullptr; }
        if (ev2) { cudaEventDestroy(ev2); ev2 = nullptr; }
        if (ev3) { cudaEventDestroy(ev3); ev3 = nullptr; }
        if (ev4) { cudaEventDestroy(ev4); ev4 = nullptr; }
        if (sA) { cudaStreamDestroy(sA); sA = nullptr; }
        if (sB) { cudaStreamDestroy(sB); sB = nullptr; }
        if (sC) { cudaStreamDestroy(sC); sC = nullptr; }
        if (h_rt_pinned) { cudaFreeHost(h_rt_pinned); h_rt_pinned = nullptr; }
        for (void* p : allocs) cudaFree(p);
        allocs.clear();
    }
    ~CudaClothEngine() { destroy(); }

    // Helper: capture 2-stream concurrent narrowband compaction (assumes nb_prep already ran on sA)
    void emit_nb_compact_streams(int set_has_prev = 0) {
        int fblk = (S.F + 255) / 256;
        int eblk = (S.E + 255) / 256;
        CUDA_CHECK(cudaEventRecord(ev1, sA));
        CUDA_CHECK(cudaStreamWaitEvent(sB, ev1, 0));

        // Stream A: EE AABBs + EE compact
        if (S.E > 0) {
            nb_build_edge_aabbs_kernel<<<eblk, 256, 0, sA>>>(S);
            nb_compact_ee_kernel<<<dyn_blocks, 256, 0, sA>>>(S);
        }
        // Stream B: VT AABBs + VT compact
        if (S.F > 0) {
            nb_build_face_aabbs_kernel<<<fblk, 256, 0, sB>>>(S);
            nb_compact_vt_kernel<<<dyn_blocks, 256, 0, sB>>>(S);
        }

        CUDA_CHECK(cudaEventRecord(ev2, sB));
        CUDA_CHECK(cudaStreamWaitEvent(sA, ev2, 0));
        nb_clamp_counts_kernel<<<1, 1, 0, sA>>>(S, set_has_prev);
    }

    // Helper: emit full 2-stream concurrent outer hash (VT || EE) + narrowband build into GraphSeq
    void emit_refresh_outer(GraphSeq& g, const Vec3* x_ptr) {
        int vblk = (S.V + 255) / 256;
        int fblk = (S.F + 255) / 256;
        int eblk = (S.E + 255) / 256;
        int n_vq = (S.surf_verts != nullptr) ? S.n_surf_v : S.V;
        int vwblk = (n_vq + 7) / 8; // 8 warps per 256-thread block
        int ewblk = (S.E + 7) / 8;

        g.capture([&]() {
            outer_copy_ref_kernel<<<vblk, 256, 0, sA>>>(S, x_ptr);
            CUDA_CHECK(cudaEventRecord(ev1, sA));
            CUDA_CHECK(cudaStreamWaitEvent(sB, ev1, 0));

            // Stream A: EE 32^3 spatial hash -> outer_ee
            if (S.E > 0) {
                hash_reset_slot_kernel<<<1, 1, 0, sA>>>(h_ee.max_ext, &S.outer_counts[1]);
                hash_prim_prep_kernel<<<eblk, 256, 0, sA>>>(S.E, 2, x_ptr, S.edges, h_ee.cx, h_ee.cy, h_ee.cz, h_ee.uaabb, h_ee.max_ext);
                hash_keys_hist_kernel<<<eblk, 256, 0, sA>>>(S.E, S.query_radius, 1, h_ee.cx, h_ee.cy, h_ee.cz, h_ee.max_ext, h_ee.keys, h_ee.cell_counts, h_ee.inv_cell);
                hash_prefix_block_kernel<<<32, 256, 0, sA>>>(h_ee.cell_counts, h_ee.cell_offsets, h_ee.block_sums);
                hash_prefix_top_kernel<<<1, 32, 0, sA>>>(h_ee.block_sums, h_ee.cell_offsets);
                hash_prefix_add_kernel<<<32, 256, 0, sA>>>(h_ee.block_sums, h_ee.cell_offsets, h_ee.cell_cursors, h_ee.cell_counts);
                hash_scatter_pack_kernel<<<eblk, 256, 0, sA>>>(
                    S.E, 2, x_ptr, S.edges, h_ee.keys, h_ee.uaabb, h_ee.cell_cursors, h_ee.order,
                    h_ee.v0, h_ee.v1, h_ee.v2, h_ee.p0, h_ee.p1, h_ee.p2, h_ee.paabb);
                hash_query_ee_warp_kernel<<<ewblk, 256, 0, sA>>>(
                    S.E, h_ee.order, h_ee.keys, h_ee.cell_offsets, h_ee.v0, h_ee.v1, h_ee.p0, h_ee.p1, h_ee.paabb,
                    S.ee_filt_off, S.ee_filt_tgt, S.query_radius, S.edge_eps, S.ee_cap, S.outer_ee, &S.outer_counts[1]);
                hash_clamp_count_kernel<<<1, 1, 0, sA>>>(&S.outer_counts[1], S.ee_cap, &S.outer_counts[5]);
            }

            // Stream B: VT 32^3 spatial hash -> outer_vt
            if (S.F > 0) {
                hash_reset_slot_kernel<<<1, 1, 0, sB>>>(h_vt.max_ext, &S.outer_counts[0]);
                hash_prim_prep_kernel<<<fblk, 256, 0, sB>>>(S.F, 3, x_ptr, S.faces, h_vt.cx, h_vt.cy, h_vt.cz, h_vt.uaabb, h_vt.max_ext);
                hash_keys_hist_kernel<<<fblk, 256, 0, sB>>>(S.F, S.query_radius, 0, h_vt.cx, h_vt.cy, h_vt.cz, h_vt.max_ext, h_vt.keys, h_vt.cell_counts, h_vt.inv_cell);
                hash_prefix_block_kernel<<<32, 256, 0, sB>>>(h_vt.cell_counts, h_vt.cell_offsets, h_vt.block_sums);
                hash_prefix_top_kernel<<<1, 32, 0, sB>>>(h_vt.block_sums, h_vt.cell_offsets);
                hash_prefix_add_kernel<<<32, 256, 0, sB>>>(h_vt.block_sums, h_vt.cell_offsets, h_vt.cell_cursors, h_vt.cell_counts);
                hash_scatter_pack_kernel<<<fblk, 256, 0, sB>>>(
                    S.F, 3, x_ptr, S.faces, h_vt.keys, h_vt.uaabb, h_vt.cell_cursors, h_vt.order,
                    h_vt.v0, h_vt.v1, h_vt.v2, h_vt.p0, h_vt.p1, h_vt.p2, h_vt.paabb);
                hash_query_vt_warp_kernel<<<vwblk, 256, 0, sB>>>(
                    n_vq, S.surf_verts, x_ptr, h_vt.inv_cell, h_vt.cell_offsets, h_vt.order,
                    h_vt.v0, h_vt.v1, h_vt.v2, h_vt.p0, h_vt.p1, h_vt.p2, h_vt.paabb,
                    S.vt_filt_off, S.vt_filt_tgt, S.query_radius, S.vt_cap, S.outer_vt, &S.outer_counts[0]);
                hash_clamp_count_kernel<<<1, 1, 0, sB>>>(&S.outer_counts[0], S.vt_cap, &S.outer_counts[5]);
            }

            CUDA_CHECK(cudaEventRecord(ev2, sB));
            CUDA_CHECK(cudaStreamWaitEvent(sA, ev2, 0));

            // Immediately build narrowband at x_ptr!
            nb_prep_build_kernel<<<vblk, 256, 0, sA>>>(S, x_ptr);
            emit_nb_compact_streams(0);
        });
    }

    void emit_build_narrowband(GraphSeq& g, const Vec3* c_pos, int set_has_prev) {
        int vblk = (S.V + 255) / 256;
        g.capture([&]() {
            nb_prep_build_kernel<<<vblk, 256, 0, sA>>>(S, c_pos);
            emit_nb_compact_streams(set_has_prev);
        });
    }

    void emit_rebuild_narrowband_expanded(GraphSeq& g, const Vec3* c_pos) {
        int vblk = (S.V + 255) / 256;
        g.capture([&]() {
            nb_prep_expand_kernel<<<vblk, 256, 0, sA>>>(S, c_pos);
            emit_nb_compact_streams(0);
        });
    }

    // Helper: 2-stream concurrent DAT bounds + truncation (VT || EE)
    void emit_dat_truncate_body(
        GraphSeq& g, const Vec3* orig,
        const PairI32* vt_list, const int32_t* vt_cnt,
        const PairI32* ee_list, const int32_t* ee_cnt
    ) {
        int fblk = (S.F + 255) / 256;
        int eblk = (S.E + 255) / 256;
        g.capture([&]() {
            CUDA_CHECK(cudaEventRecord(ev1, sA));
            CUDA_CHECK(cudaStreamWaitEvent(sB, ev1, 0));
            if (S.E > 0) {
                dat_build_edge_bounds_kernel<<<eblk, 256, 0, sA>>>(S, orig, ee_cnt);
                dat_ee_truncate_kernel<<<dyn_blocks * 2, 128, 0, sA>>>(S, orig, ee_list, ee_cnt);
            }
            if (S.F > 0) {
                dat_build_face_bounds_kernel<<<fblk, 256, 0, sB>>>(S, orig, vt_cnt);
                dat_vt_truncate_kernel<<<dyn_blocks * 2, 128, 0, sB>>>(S, orig, vt_list, vt_cnt);
            }
            CUDA_CHECK(cudaEventRecord(ev2, sB));
            CUDA_CHECK(cudaStreamWaitEvent(sA, ev2, 0));
        });
    }

    void build_step_graph() {
        CUDA_CHECK(cudaGraphCreate(&root_graph, 0));
        GraphSeq root{root_graph, root_graph, sA, sB, sC, ev1, ev2, ev3, ev4, nullptr};

        int vblk = (S.V + 255) / 256;
        int fblk = (S.F + 255) / 256;
        int hblk = (S.H + 255) / 256;
        int feblk = (S.F + S.E + 255) / 256;
        float cull_r = fmaxf(0.05f, S.body_radius + S.query_radius);

        // -----------------------------------------------------------------
        // 1. Prepare Step (Inertial + L-BFGS Reset)
        // -----------------------------------------------------------------
        auto h_iter_while = root.make_handle(1);
        cudaGraphConditionalHandle h_need_init_outer{};
        if (use_dat) h_need_init_outer = root.make_handle(0);

        root.capture([&]() {
            prepare_step_kernel<<<vblk, 256, 0, sA>>>(S, d_rt, use_dat, d_any_moved, h_need_init_outer, h_iter_while);
        });
        cudaGraphNode_t prep_node = root.tail;

        // -----------------------------------------------------------------
        // 2A. Parallel DAG Branch 1: Body Update + Conditional BVH Refit + Safe-Ball Query
        //     (100% independent of SE(3) + Predictor DAT; runs CONCURRENTLY on GPU!)
        // -----------------------------------------------------------------
        cudaGraphNode_t body_tail = nullptr;
        if (S.n_body_comps > 0 && n_bverts > 0) {
            GraphSeq body_seq{root_graph, root_graph, sA, sB, sC, ev1, ev2, ev3, ev4, prep_node};
            auto h_body_moved = body_seq.make_handle(0);
            body_seq.capture([&]() {
                body_check_motion_step_kernel<<<(n_bverts + 255) / 256, 256, 0, sA>>>(
                    n_bverts, &d_rt->body_seq, &d_rt->step_idx,
                    d_body_prev_built, d_body_next, d_body_curr, d_any_moved
                );
                set_cond_from_i32_kernel<<<1, 1, 0, sA>>>(d_any_moved, h_body_moved);
            });
            cudaGraph_t body_br[2];
            body_seq.add_if(h_body_moved, 2, body_br);
            {
                auto g_then = body_seq.sub(body_br[0]);
                g_then.capture([&]() {
                    body_comp_disp_kernel<<<S.n_body_comps, 256, 0, sA>>>(
                        S.n_body_comps, d_bdescs, d_bcomp_verts, d_body_next, d_body_prev_built, d_bvnorm, d_comp_disp, d_any_moved);
                    body_face_normals_kernel<<<(total_bfaces + 255) / 256, 256, 0, sA>>>(
                        total_bfaces, d_bfaces, d_body_next, d_bfnorm, d_bvnorm, d_bfbox, d_any_moved);
                    dim3 bgrid((max_comp_leaves + 255) / 256, S.n_body_comps);
                    body_bvh_refit_bottomup_kernel<<<bgrid, 256, 0, sA>>>(
                        S.n_body_comps, d_bdescs, d_bleaves, d_bprim_ord, d_bparent, d_bfbox, d_bnodes, d_bvisited, d_any_moved);
                });
                auto g_else = body_seq.sub(body_br[1]);
                g_else.capture([&]() {
                    body_zero_disp_kernel<<<(S.n_body_comps + 255) / 256, 256, 0, sA>>>(S.n_body_comps, d_comp_disp);
                });
            }
            body_seq.capture([&]() {
                body_query_safe_kernel<<<vblk, 256, 0, sA>>>(
                    S.V, S.n_body_comps, S.pos, S.vel, d_cloth_prev_bq,
                    S.dt, S.body_radius, cull_r,
                    d_bdescs, d_bnodes, d_bprim_ord, d_bfaces, d_beof, d_bfnorm, d_bvnorm,
                    d_body_curr, d_body_next, d_comp_disp,
                    d_body_pt, d_body_disp, d_body_norm, d_body_safe
                );
            });
            body_tail = body_seq.tail;
        }

        // -----------------------------------------------------------------
        // 2B. Parallel DAG Branch 2: Outer/SE(3) + Predictor DAT
        // -----------------------------------------------------------------
        if (use_dat) {
            // 2a. Init Outer OR GPU SE(3) Rigid Recentering
            cudaGraph_t outer_br[2];
            root.add_if(h_need_init_outer, 2, outer_br);
            {
                auto g_init = root.sub(outer_br[0]);
                emit_refresh_outer(g_init, S.pos);

                auto g_se3 = root.sub(outer_br[1]);
                auto h_do_se3 = root.make_handle(0);
                g_se3.capture([&]() {
                    se3_reset_kernel<<<1, 32, 0, sA>>>(S);
                    se3_means_kernel<<<vblk, 256, 0, sA>>>(S);
                    se3_decide_kernel<<<1, 1, 0, sA>>>(S, h_do_se3);
                });
                cudaGraph_t se3_body = nullptr;
                g_se3.add_if(h_do_se3, 1, &se3_body);
                auto g_se3_do = root.sub(se3_body);
                g_se3_do.capture([&]() {
                    se3_cov_kernel<<<vblk, 256, 0, sA>>>(S);
                    se3_solve_polar_kernel<<<1, 1, 0, sA>>>(S);
                    se3_cheb_bounds_kernel<<<vblk, 256, 0, sA>>>(S);
                    se3_verify_kernel<<<vblk, 256, 0, sA>>>(S);
                    se3_commit_kernel<<<vblk, 256, 0, sA>>>(S);
                });
            }

            // 2b. Predictor Inside Narrowband Check -> IF-ELSE Predictor DAT
            auto h_pred_inside = root.make_handle(0);
            root.capture([&]() {
                pred_init_flag_kernel<<<1, 1, 0, sA>>>(S);
                pred_check_inside_kernel<<<vblk, 256, 0, sA>>>(S);
                set_cond_from_i32_kernel<<<1, 1, 0, sA>>>(&S.flags[2], h_pred_inside);
            });
            cudaGraph_t pred_br[2];
            root.add_if(h_pred_inside, 2, pred_br);
            {
                // THEN: inside narrowband (fast two-level predictor DAT!)
                auto g_in = root.sub(pred_br[0]);
                auto h_in_pairs = root.make_handle(0);
                g_in.capture([&]() {
                    dat_prep_from_prop_kernel<<<vblk, 256, 0, sA>>>(
                        S, S.pred_target, S.pos, &S.sub_counts[0], &S.sub_counts[1], 1, h_in_pairs);
                });
                cudaGraph_t in_dat_g = nullptr;
                g_in.add_if(h_in_pairs, 1, &in_dat_g);
                auto g_in_dat = root.sub(in_dat_g);
                emit_dat_truncate_body(g_in_dat, S.pos, S.dat_vt, &S.sub_counts[0], S.dat_ee, &S.sub_counts[1]);

                auto h_in_sw = root.make_handle(2);
                g_in.capture([&]() {
                    dat_apply_kernel<<<vblk, 256, 0, sA>>>(S, S.pos, S.cand, 1, 1);
                    set_refresh_switch_kernel<<<1, 1, 0, sA>>>(S, h_in_sw);
                });
                cudaGraph_t in_sw_g[2];
                g_in.add_switch(h_in_sw, 2, in_sw_g);
                auto g_in_o = root.sub(in_sw_g[0]);
                emit_refresh_outer(g_in_o, S.cand);
                auto g_in_i = root.sub(in_sw_g[1]);
                emit_rebuild_narrowband_expanded(g_in_i, S.cand);

                // ELSE: outside narrowband (outer predictor DAT + rebuild narrowband)
                auto g_out = root.sub(pred_br[1]);
                auto h_out_pairs = root.make_handle(0);
                g_out.capture([&]() {
                    dat_prep_from_prop_kernel<<<vblk, 256, 0, sA>>>(
                        S, S.pred_target, S.pos, &S.outer_counts[0], &S.outer_counts[1], 0, h_out_pairs);
                });
                cudaGraph_t out_dat_g = nullptr;
                g_out.add_if(h_out_pairs, 1, &out_dat_g);
                auto g_out_dat = root.sub(out_dat_g);
                emit_dat_truncate_body(g_out_dat, S.pos, S.outer_vt, &S.outer_counts[0], S.outer_ee, &S.outer_counts[1]);

                auto h_out_ref = root.make_handle(0);
                g_out.capture([&]() {
                    dat_apply_kernel<<<vblk, 256, 0, sA>>>(S, S.pos, S.cand, 0, 0);
                    set_cond_from_i32_kernel<<<1, 1, 0, sA>>>(&S.flags[0], h_out_ref);
                });
                cudaGraph_t out_ref_br[2];
                g_out.add_if(h_out_ref, 2, out_ref_br);
                auto g_out_o = root.sub(out_ref_br[0]);
                emit_refresh_outer(g_out_o, S.cand);
                auto g_out_nb = root.sub(out_ref_br[1]);
                emit_build_narrowband(g_out_nb, S.cand, 1);
            }
        } else {
            root.capture([&]() {
                copy_vec3_kernel<<<vblk, 256, 0, sA>>>(S.V, S.pred_target, S.cand);
            });
        }

        // -----------------------------------------------------------------
        // 3. Optimization Loop: WHILE(h_iter_while) — Joins BOTH Body & Broadphase DAG branches!
        // -----------------------------------------------------------------
        cudaGraph_t loop_body = nullptr;
        root.add_while(h_iter_while, &loop_body, body_tail ? &body_tail : nullptr, body_tail ? 1 : 0);
        {
            auto g_it = root.sub(loop_body);
            cudaGraphConditionalHandle h_it_sw{};
            if (use_dat) h_it_sw = root.make_handle(2);
            int eblk = (S.E + 255) / 256;

            // ONE continuous 3-stream capture for ENTIRE iteration:
            //   3-Stream Grad+HDiag -> Zero-Stack L-BFGS -> 2-Stream Narrowband DAT -> Apply!
            g_it.capture([&]() {
                bool has_self_c = (S.cloth_stiffness > 0.0f && (S.F + S.E) > 0);
                if (has_self_c) {
                    // Fork: Stream A (vertex_grad_hdiag) || Stream B (build_contact_aabbs)
                    CUDA_CHECK(cudaEventRecord(ev1, sA));
                    CUDA_CHECK(cudaStreamWaitEvent(sB, ev1, 0));

                    vertex_grad_hdiag_kernel<<<vblk, 256, 0, sA>>>(S);
                    CUDA_CHECK(cudaEventRecord(ev2, sA)); // ev2 = vertex_grad done

                    build_contact_aabbs_kernel<<<feblk, 256, 0, sB>>>(S);
                    CUDA_CHECK(cudaEventRecord(ev3, sB)); // ev3 = contact_aabbs done

                    // 3-Way Fan-Out:
                    if (S.n_tets > 0) {
                        tet_grad_hdiag_kernel<<<(S.n_tets + 255) / 256, 256, 0, sA>>>(S);
                        if (S.n_stitches > 0 || S.n_attach > 0) {
                            int n_sa = std::max(S.n_stitches, S.n_attach);
                            stitch_attach_grad_kernel<<<(n_sa + 255) / 256, 256, 0, sA>>>(S);
                        }
                    } else {
                        int n_sa = std::max(S.n_stitches, S.n_attach);
                        int sablk = (n_sa > 0) ? ((n_sa + 255) / 256) : 0;
                        int tot_blk = fblk + hblk + sablk;
                        if (tot_blk > 0) cloth_elastic_grad_kernel<<<tot_blk, 256, 0, sA>>>(S, fblk, hblk);
                    }

                    CUDA_CHECK(cudaStreamWaitEvent(sB, ev2, 0));
                    if (S.E > 0) cloth_ee_grad_kernel<<<dyn_blocks, 256, 0, sB>>>(S);
                    CUDA_CHECK(cudaEventRecord(ev1, sB));

                    CUDA_CHECK(cudaStreamWaitEvent(sC, ev2, 0));
                    CUDA_CHECK(cudaStreamWaitEvent(sC, ev3, 0));
                    if (S.F > 0) cloth_vt_grad_kernel<<<dyn_blocks, 256, 0, sC>>>(S);
                    CUDA_CHECK(cudaEventRecord(ev4, sC));

                    CUDA_CHECK(cudaStreamWaitEvent(sA, ev1, 0));
                    CUDA_CHECK(cudaStreamWaitEvent(sA, ev4, 0));
                } else {
                    // Pure linear path for contact-free scenes (zero empty event forks/joins!)
                    vertex_grad_hdiag_kernel<<<vblk, 256, 0, sA>>>(S);
                    if (S.n_tets > 0) {
                        tet_grad_hdiag_kernel<<<(S.n_tets + 255) / 256, 256, 0, sA>>>(S);
                        if (S.n_stitches > 0 || S.n_attach > 0) {
                            int n_sa = std::max(S.n_stitches, S.n_attach);
                            stitch_attach_grad_kernel<<<(n_sa + 255) / 256, 256, 0, sA>>>(S);
                        }
                    } else {
                        int n_sa = std::max(S.n_stitches, S.n_attach);
                        int sablk = (n_sa > 0) ? ((n_sa + 255) / 256) : 0;
                        int tot_blk = fblk + hblk + sablk;
                        if (tot_blk > 0) cloth_elastic_grad_kernel<<<tot_blk, 256, 0, sA>>>(S, fblk, hblk);
                    }
                }

                // Two-Level Additive SPD Preconditioned L-BFGS (M = 6, static S^2 CSR — 4 kernels/iter!)
                // M^{-1} = c0 * P^{-1} + c1 * S^2 * (S^2 P)^{-1} * S^2
                cblbfgs_smooth2_reduce_kernel<<<S.n_lbfgs_blocks, 256, 0, sA>>>(S);
                cblbfgs_finish_solve_kernel<<<1, 256, 0, sA>>>(S);
                cblbfgs_tl_apply_pre_kernel<<<vblk, 256, 0, sA>>>(S, use_dat);

                if (use_dat) {
                    tl_smooth2_post_dat_kernel<<<vblk, 256, 0, sA>>>(S);
                    // Direct 2-stream DAT (ZERO conditional node flush; kernels early-return when count==0!)
                    CUDA_CHECK(cudaEventRecord(ev1, sA));
                    CUDA_CHECK(cudaStreamWaitEvent(sB, ev1, 0));
                    if (S.E > 0) {
                        dat_build_edge_bounds_kernel<<<eblk, 256, 0, sA>>>(S, S.cand, &S.sub_counts[1]);
                        dat_ee_truncate_kernel<<<dyn_blocks * 2, 128, 0, sA>>>(S, S.cand, S.dat_ee, &S.sub_counts[1]);
                    }
                    if (S.F > 0) {
                        dat_build_face_bounds_kernel<<<fblk, 256, 0, sB>>>(S, S.cand, &S.sub_counts[0]);
                        dat_vt_truncate_kernel<<<dyn_blocks * 2, 128, 0, sB>>>(S, S.cand, S.dat_vt, &S.sub_counts[0]);
                    }
                    CUDA_CHECK(cudaEventRecord(ev2, sB));
                    CUDA_CHECK(cudaStreamWaitEvent(sA, ev2, 0));

                    dat_apply_kernel<<<vblk, 256, 0, sA>>>(S, S.cand, S.cand, 1, 0);
                    iter_post_dat_cond_kernel<<<1, 1, 0, sA>>>(S, d_rt, h_it_sw, h_iter_while);
                } else {
                    tl_smooth2_post_nodat_kernel<<<vblk, 256, 0, sA>>>(S, d_rt, h_iter_while);
                }
            });

            if (use_dat) {
                cudaGraph_t it_sw_g[2];
                g_it.add_switch(h_it_sw, 2, it_sw_g);
                auto g_it_o = root.sub(it_sw_g[0]);
                emit_refresh_outer(g_it_o, S.cand);
                auto g_it_i = root.sub(it_sw_g[1]);
                emit_rebuild_narrowband_expanded(g_it_i, S.cand);
            }
        }

        // -----------------------------------------------------------------
        // 4. Finish Substep (vel = (cand - pos)/dt; pos = cand; step_idx++)
        // -----------------------------------------------------------------
        root.capture([&]() {
            finish_step_kernel<<<vblk, 256, 0, sA>>>(S, d_rt);
        });

        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, root_graph, 0));
    }

    void init(
        int v_cnt, int f_cnt, int e_cnt, int h_cnt,
        const float* rest_xyz, const float* v_mass, const uint8_t* v_pin,
        const int32_t* f_idx, const float* dm_in, const float* f_area,
        const int32_t* h_idx, const float* b_weight, const int32_t* e_idx,
        const int32_t* vt_fo, const int32_t* vt_ft, int vt_fnnz,
        const int32_t* ee_fo, const int32_t* ee_ft, int ee_fnnz,
        int n_st, const int32_t* st_idx, const float* st_rat, float st_k,
        int n_at, const int32_t* at_ids, const float* at_tgt_xyz, float at_k,
        int b_verts, int n_comps, const int32_t* comp_f_off, const int32_t* comp_faces,
        const float* init_body_xyz,
        float p_dt, float p_grav, float p_damp,
        float p_tri_ke, float p_tri_ka, float p_b_rad, float p_b_k, float p_b_fric,
        float p_c_rad, float p_c_k, float p_c_fric, float p_fric_eps,
        float p_q_rad, float p_gamma, float p_edge_eps, float p_max_disp, int p_use_dat
    ) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&sA, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&sB, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&sC, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev1, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev2, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev3, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev4, cudaEventDisableTiming));

        int dev = 0, sm_count = 66;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev));
        dyn_blocks = sm_count * 4;

        S.V = v_cnt; S.F = f_cnt; S.E = e_cnt; S.H = h_cnt;
        S.n_body_comps = n_comps;
        S.n_stitches = n_st; S.n_attach = n_at;
        S.n_lbfgs_blocks = (v_cnt + 255) / 256;
        S.stitch_stiffness = st_k; S.attach_stiffness = at_k;
        use_dat = p_use_dat;

        S.dt = p_dt; S.inv_dt = 1.0f / p_dt; S.inv_dt2 = S.inv_dt * S.inv_dt;
        S.gravity = p_grav;
        S.damping = (p_damp > 0.0f) ? expf(-p_damp * p_dt) : 1.0f;
        S.mu = p_tri_ke;
        S.bulk = p_tri_ka + p_tri_ke;
        S.slope = (S.bulk * (1e-10f - 1.0f) - S.mu) / 2e-10f;
        S.body_radius = p_b_rad; S.body_stiffness = p_b_k; S.body_friction = p_b_fric;
        S.cloth_radius = p_c_rad; S.cloth_stiffness = p_c_k; S.cloth_friction = p_c_fric;
        S.fric_eps = p_fric_eps * p_dt;
        S.query_radius = p_q_rad;
        S.dat_gamma = p_gamma;
        S.dat_radius = p_gamma * p_q_rad * 0.5f;
        S.edge_eps = p_edge_eps;
        S.max_vert_disp = p_max_disp;
        S.alpha0 = 0.85f; S.clear_thresh = 2.0f; S.gamma_max = 4.0f;
        S.tl_w = 0.45f; S.tl_c0 = 0.20f; S.tl_c1 = 0.80f; S.vol_h_scale = 0.35f;

        // Precompute static rest-pose isotropic diagonal Hessian on host
        std::vector<float> sh(v_cnt, 0.0f);
        float coeff = S.mu + 0.5f * S.bulk;
        for (int f = 0; f < f_cnt; ++f) {
            int i0 = f_idx[3*f], i1 = f_idx[3*f+1], i2 = f_idx[3*f+2];
            float d00 = dm_in[4*f], d01 = dm_in[4*f+1], d10 = dm_in[4*f+2], d11 = dm_in[4*f+3];
            float w1 = d00*d00 + d01*d01, w2 = d10*d10 + d11*d11;
            float w0 = (d00+d10)*(d00+d10) + (d01+d11)*(d01+d11);
            float ac = f_area[f] * coeff;
            sh[i0] += ac * w0; sh[i1] += ac * w1; sh[i2] += ac * w2;
        }
        auto get_r = [&](int i) -> Vec3 { return {rest_xyz[3*i], rest_xyz[3*i+1], rest_xyz[3*i+2]}; };
        for (int h = 0; h < h_cnt; ++h) {
            int i0 = h_idx[4*h], i1 = h_idx[4*h+1], i2 = h_idx[4*h+2], i3 = h_idx[4*h+3];
            Vec3 a = get_r(i2) - get_r(i0), b = get_r(i3) - get_r(i0);
            Vec3 c = get_r(i3) - get_r(i1), d = get_r(i2) - get_r(i1);
            float el = length(get_r(i3) - get_r(i2));
            float al = std::max(length(cross(a, b)), 1e-6f);
            float bl = std::max(length(cross(c, d)), 1e-6f);
            float w = b_weight[h];
            float c0 = 0.5f * w * (el / al) * (el / al);
            float c1 = 0.5f * w * (el / bl) * (el / bl);
            sh[i0] += c0; sh[i1] += c1; sh[i2] += 0.25f * (c0 + c1); sh[i3] += 0.25f * (c0 + c1);
        }
        for (int s = 0; s < n_st; ++s) {
            int i0 = st_idx[3*s], i1 = st_idx[3*s+1], i2 = st_idx[3*s+2];
            float r = st_rat[s];
            sh[i0] += st_k; sh[i1] += st_k * (1.0f - r) * (1.0f - r); sh[i2] += st_k * r * r;
        }
        for (int a = 0; a < n_at; ++a) sh[at_ids[a]] += at_k;

        // Extract pin vertex IDs for moving-pin sequences (e.g. twist)
        std::vector<int32_t> pin_ids_vec;
        for (int i = 0; i < v_cnt; ++i) {
            if (v_pin && v_pin[i] != 0) pin_ids_vec.push_back(i);
        }
        S.n_pins = (int)pin_ids_vec.size();
        S.pin_ids = (S.n_pins > 0) ? d_upload(pin_ids_vec.data(), pin_ids_vec.size()) : nullptr;

        h_static_h = sh;
        h_faces.assign(f_idx, f_idx + 3 * f_cnt);
        h_edges.assign(e_idx, e_idx + 2 * e_cnt);
        if (v_pin) h_pinned.assign(v_pin, v_pin + v_cnt);
        else h_pinned.assign(v_cnt, 0);
        build_and_upload_s2(nullptr, 0);

        // Upload static cloth arrays
        S.mass = d_upload(v_mass, v_cnt);
        S.pinned = d_upload(v_pin, v_cnt);
        S.faces = d_upload(f_idx, 3 * f_cnt);
        S.dm_inv = d_upload(dm_in, 4 * f_cnt);
        S.face_area = d_upload(f_area, f_cnt);
        S.hinges = d_upload(h_idx, 4 * h_cnt);
        S.bend_weight = d_upload(b_weight, h_cnt);
        S.edges = d_upload(e_idx, 2 * e_cnt);
        S.static_h = d_upload(sh.data(), v_cnt);
        S.vt_filt_off = d_upload(vt_fo, v_cnt + 1);
        S.vt_filt_tgt = d_upload(vt_ft, vt_fnnz);
        S.ee_filt_off = d_upload(ee_fo, e_cnt + 1);
        S.ee_filt_tgt = d_upload(ee_ft, ee_fnnz);

        if (n_st > 0) {
            S.stitch_idx = d_upload(st_idx, 3 * n_st);
            S.stitch_ratio = d_upload(st_rat, n_st);
        }
        if (n_at > 0 && at_tgt_xyz != nullptr) {
            S.attach_ids = d_upload(at_ids, n_at);
            std::vector<Vec3> at_v(n_at);
            for (int i = 0; i < n_at; ++i) at_v[i] = {at_tgt_xyz[3*i], at_tgt_xyz[3*i+1], at_tgt_xyz[3*i+2]};
            S.attach_targets = d_upload(at_v.data(), n_at);
        }

        // Dynamic cloth/tet state
        S.pos = d_alloc<Vec3>(v_cnt);
        S.vel = d_alloc<Vec3>(v_cnt);
        S.inertial = d_alloc<Vec3>(v_cnt);
        S.pred_target = S.inertial;
        S.cand = d_alloc<Vec3>(v_cnt);
        S.grad = d_alloc<Vec3>(v_cnt);
        S.hdiag = d_alloc<float>(6 * v_cnt);
        S.pin_targets = nullptr;
        S.n_tets = 0; S.n_surf_v = 0; S.predictor_gravity = 0;
        S.surf_verts = nullptr; S.tets = nullptr; S.tet_dm_inv = nullptr; S.tet_vol = nullptr;

        S.outer_counts = d_alloc<int32_t>(8);
        CUDA_CHECK(cudaMemset(S.outer_counts, 0, 8 * sizeof(int32_t)));
        S.sub_counts = d_alloc<int32_t>(4);
        CUDA_CHECK(cudaMemset(S.sub_counts, 0, 4 * sizeof(int32_t)));

        bool need_self_contact = (use_dat != 0 || S.cloth_stiffness > 0.0f);
        if (need_self_contact) {
            S.vt_cap = std::max(2621440, 64 * v_cnt);
            S.ee_cap = std::max(5242880, 96 * e_cnt);
            S.outer_ref = d_alloc<Vec3>(v_cnt);
            S.outer_ref_base = d_alloc<Vec3>(v_cnt);
            S.outer_vt = d_alloc<PairI32>(S.vt_cap);
            S.outer_ee = d_alloc<PairI32>(S.ee_cap);

            // Dedicated VT and EE spatial hash scratch for concurrent hashing
            alloc_hash_slot(h_vt, std::max(1, f_cnt));
            alloc_hash_slot(h_ee, std::max(1, e_cnt));

            // Narrowband & DAT scratch
            S.sub_ref = d_alloc<Vec3>(v_cnt);
            S.sub_ref_base = d_alloc<Vec3>(v_cnt);
            S.prev_post_pred = d_alloc<Vec3>(v_cnt);
            CUDA_CHECK(cudaMemset(S.prev_post_pred, 0, v_cnt * sizeof(Vec3)));
            S.r_v = d_alloc<float>(v_cnt);
            S.nb_f = d_alloc<AABB6>(f_cnt); S.nb_e = d_alloc<AABB6>(e_cnt);
            S.dat_vt = d_alloc<PairI32>(S.vt_cap); S.dat_ee = d_alloc<PairI32>(S.ee_cap);
            S.grad_vt = d_alloc<PairI32>(S.vt_cap); S.grad_ee = d_alloc<PairI32>(S.ee_cap);
            S.c_v = d_alloc<AABB6>(v_cnt); S.c_f = d_alloc<AABB6>(f_cnt); S.c_e = d_alloc<AABB6>(e_cnt);
            S.se3_buf = d_alloc<float>(16); S.se3_fbuf = d_alloc<float>(20);
        } else {
            S.vt_cap = 0; S.ee_cap = 0;
            S.outer_ref = nullptr; S.outer_ref_base = nullptr;
            S.outer_vt = nullptr; S.outer_ee = nullptr;
            S.sub_ref = nullptr; S.sub_ref_base = nullptr; S.prev_post_pred = nullptr;
            S.r_v = nullptr; S.nb_f = nullptr; S.nb_e = nullptr;
            S.dat_vt = nullptr; S.dat_ee = nullptr; S.grad_vt = nullptr; S.grad_ee = nullptr;
            S.c_v = nullptr; S.c_f = nullptr; S.c_e = nullptr;
            S.se3_buf = nullptr; S.se3_fbuf = nullptr;
        }

        S.dat_disp = d_alloc<Vec3>(v_cnt); S.fractions = d_alloc<float>(v_cnt);
        S.flags = d_alloc<int32_t>(8);

        S.hist_prev = d_alloc<Vec3>(3 * v_cnt);
        S.hist_slots = d_alloc<Vec3>(6 * 3 * v_cnt);
        S.inv_gtil = d_alloc<InvGTil>(v_cnt);
        S.tl_buf_a = d_alloc<Vec3>(v_cnt);
        S.lbfgs_partials = d_alloc<float>(S.n_lbfgs_blocks * 64);
        S.lbfgs_si = d_alloc<int32_t>(16);
        S.lbfgs_sf = d_alloc<float>(64);
        S.lbfgs_wf = d_alloc<float>(64);
        S.lbfgs_coeffs = d_alloc<float>(16);
        S.counters = d_alloc<int64_t>(8);
        CUDA_CHECK(cudaMemset(S.counters, 0, 8 * sizeof(int64_t)));

        d_rt = d_alloc<StepRuntime>(1);
        CUDA_CHECK(cudaHostAlloc(&h_rt_pinned, sizeof(StepRuntime), cudaHostAllocDefault));

        // Build and upload watertight body BVH
        n_bverts = b_verts;
        if (n_comps > 0 && b_verts > 0) {
            HostBodyBuilder hb;
            hb.build(n_comps, comp_f_off, comp_faces, b_verts, init_body_xyz);
            total_bfaces = (int)(hb.faces.size() / 3);
            total_bnodes = (int)hb.nodes.size();
            max_comp_leaves = 0;
            for (const auto& d : hb.descs) max_comp_leaves = std::max(max_comp_leaves, (int)d.num_leaves);

            d_bdescs = d_upload(hb.descs.data(), hb.descs.size());
            d_bfaces = d_upload(hb.faces.data(), hb.faces.size());
            d_beof = d_upload(hb.edge_other_face.data(), hb.edge_other_face.size());
            d_bnodes = d_upload(hb.nodes.data(), hb.nodes.size());
            d_bparent = d_upload(hb.node_parent.data(), hb.node_parent.size());
            d_bleaves = d_upload(hb.leaf_nodes.data(), hb.leaf_nodes.size());
            d_bprim_ord = d_upload(hb.prim_order.data(), hb.prim_order.size());
            d_bcomp_verts = d_upload(hb.comp_verts.data(), hb.comp_verts.size());
            d_bvisited = d_alloc<int32_t>(total_bnodes);
            CUDA_CHECK(cudaMemset(d_bvisited, 0, total_bnodes * sizeof(int32_t)));

            std::vector<Vec3> b_init(b_verts);
            for (int i = 0; i < b_verts; ++i)
                b_init[i] = {init_body_xyz[3*i], init_body_xyz[3*i+1], init_body_xyz[3*i+2]};
            d_body_curr = d_upload(b_init.data(), b_verts);
            d_body_next = d_upload(b_init.data(), b_verts);
            d_body_prev_built = d_alloc<Vec3>(b_verts);
            std::vector<Vec3> b_sent(b_verts, Vec3(1e20f));
            CUDA_CHECK(cudaMemcpy(d_body_prev_built, b_sent.data(), b_verts * sizeof(Vec3), cudaMemcpyHostToDevice));

            d_bfnorm = d_alloc<Vec3>(total_bfaces);
            d_bvnorm = d_alloc<Vec3>(b_verts);
            d_bfbox = d_alloc<AABB6>(total_bfaces);
            d_comp_disp = d_alloc<float>(n_comps);
            d_any_moved = d_alloc<int32_t>(1);
            d_cloth_prev_bq = d_alloc<Vec3>(v_cnt);
            CUDA_CHECK(cudaMemset(d_cloth_prev_bq, 0, v_cnt * sizeof(Vec3)));
            d_body_safe = d_alloc<float>(v_cnt * n_comps);
            fill_float_kernel<<<(v_cnt * n_comps + 255) / 256, 256, 0, sA>>>(v_cnt * n_comps, d_body_safe, -1.0f);
            d_body_pt = d_alloc<Vec3>(v_cnt * n_comps);
            d_body_disp = d_alloc<Vec3>(v_cnt * n_comps);
            d_body_norm = d_alloc<Vec3>(v_cnt * n_comps);

            S.body_pt = d_body_pt;
            S.body_disp = d_body_disp;
            S.body_norm = d_body_norm;
        }

        // Graph is instantiated lazily on first step (allows optional set_tets() after init)
        CUDA_CHECK(cudaStreamSynchronize(sA));
    }

    void set_tets(
        int n_tets, const int32_t* tets, const float* tet_dm_inv, const float* tet_vol_scaled,
        float tet_mu, float tet_lam, int predictor_gravity
    ) {
        if (graph_exec) { cudaGraphExecDestroy(graph_exec); graph_exec = nullptr; }
        if (root_graph) { cudaGraphDestroy(root_graph); root_graph = nullptr; }

        S.n_tets = n_tets;
        S.tet_mu = tet_mu;
        S.tet_lam = tet_lam;
        S.predictor_gravity = predictor_gravity;
        if (predictor_gravity) {
            S.pred_target = d_alloc<Vec3>(S.V);
        } else {
            S.pred_target = S.inertial;
        }
        if (n_tets > 0) {
            S.gamma_max = 12.0f;
            S.tets = d_upload(tets, 4 * n_tets);
            S.tet_dm_inv = d_upload(tet_dm_inv, 9 * n_tets);
            S.tet_vol = d_upload(tet_vol_scaled, n_tets);
            build_and_upload_s2(tets, n_tets);

            // Fold static rest-pose isotropic shear diagonal mu * ||w_a||^2 * vt into static_h!
            std::vector<float> sh = h_static_h;
            for (int t = 0; t < n_tets; ++t) {
                int i = tets[4*t], j = tets[4*t+1], k = tets[4*t+2], l = tets[4*t+3];
                const float* d = tet_dm_inv + 9*t;
                float wj0=d[0], wj1=d[1], wj2=d[2];
                float wk0=d[3], wk1=d[4], wk2=d[5];
                float wl0=d[6], wl1=d[7], wl2=d[8];
                float wi0=-(wj0+wk0+wl0), wi1=-(wj1+wk1+wl1), wi2=-(wj2+wk2+wl2);
                float vm = tet_vol_scaled[t] * tet_mu;
                sh[i] += vm * (wi0*wi0 + wi1*wi1 + wi2*wi2);
                sh[j] += vm * (wj0*wj0 + wj1*wj1 + wj2*wj2);
                sh[k] += vm * (wk0*wk0 + wk1*wk1 + wk2*wk2);
                sh[l] += vm * (wl0*wl0 + wl1*wl1 + wl2*wl2);
            }
            CUDA_CHECK(cudaMemcpy(S.static_h, sh.data(), S.V * sizeof(float), cudaMemcpyHostToDevice));

            // Extract unique surface vertices from boundary faces for fast VT hashing!
            if (!h_faces.empty()) {
                std::vector<uint8_t> seen(S.V, 0);
                std::vector<int32_t> sv;
                for (int32_t vid : h_faces) {
                    if (vid >= 0 && vid < S.V && !seen[vid]) {
                        seen[vid] = 1;
                        sv.push_back(vid);
                    }
                }
                S.n_surf_v = (int)sv.size();
                S.surf_verts = d_upload(sv.data(), sv.size());
            }
        }
    }

    void ensure_graph() {
        if (!graph_exec) {
            build_step_graph();
            CUDA_CHECK(cudaStreamSynchronize(sA));
        }
    }

    void set_state_gpu(const float* pos_dev, const float* vel_dev) {
        int blk = (S.V + 255) / 256;
        unpack_float3_to_vec3<<<blk, 256, 0, sA>>>(S.V, pos_dev, S.pos);
        unpack_float3_to_vec3<<<blk, 256, 0, sA>>>(S.V, vel_dev, S.vel);
        CUDA_CHECK(cudaMemsetAsync(S.outer_counts, 0, 8 * sizeof(int32_t), sA));
        CUDA_CHECK(cudaMemsetAsync(S.sub_counts, 0, 4 * sizeof(int32_t), sA));
        if (S.prev_post_pred) {
            CUDA_CHECK(cudaMemsetAsync(S.prev_post_pred, 0, S.V * sizeof(Vec3), sA));
        }
        if (S.n_body_comps > 0) {
            fill_float_kernel<<<(S.V * S.n_body_comps + 255) / 256, 256, 0, sA>>>(S.V * S.n_body_comps, d_body_safe, -1.0f);
        }
    }

    void get_state_gpu(float* pos_dev, float* vel_dev) {
        int blk = (S.V + 255) / 256;
        pack_vec3_to_float3<<<blk, 256, 0, sA>>>(S.V, S.pos, pos_dev);
        pack_vec3_to_float3<<<blk, 256, 0, sA>>>(S.V, S.vel, vel_dev);
        CUDA_CHECK(cudaStreamSynchronize(sA));
    }

    void reset_stats() {
        CUDA_CHECK(cudaMemsetAsync(S.counters, 0, 8 * sizeof(int64_t), sA));
    }

    void set_early_exit(float tol) { early_exit_tol = tol; }

    void step_many_gpu(
        int n_steps, const float* body_seq_dev, const float* attach_seq_dev,
        const float* pin_seq_dev, int iterations
    ) {
        ensure_graph();
        h_rt_pinned->body_seq = body_seq_dev;
        h_rt_pinned->attach_seq = attach_seq_dev;
        h_rt_pinned->pin_seq = pin_seq_dev;
        h_rt_pinned->step_idx = 0;
        h_rt_pinned->max_iters = iterations;
        h_rt_pinned->early_exit_tol = early_exit_tol;
        CUDA_CHECK(cudaMemcpyAsync(d_rt, h_rt_pinned, sizeof(StepRuntime), cudaMemcpyHostToDevice, sA));
        for (int s = 0; s < n_steps; ++s) {
            CUDA_CHECK(cudaGraphLaunch(graph_exec, sA));
        }
    }

    void sync() { CUDA_CHECK(cudaStreamSynchronize(sA)); }

    void get_stats(int64_t* out_cnt, int32_t* out_info, double* out_us) {
        CUDA_CHECK(cudaStreamSynchronize(sA));
        CUDA_CHECK(cudaMemcpy(out_cnt, S.counters, 5 * sizeof(int64_t), cudaMemcpyDeviceToHost));
        int32_t oc[6];
        CUDA_CHECK(cudaMemcpy(oc, S.outer_counts, 6 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int i = 0; i < 9; ++i) out_us[i] = 0.0;
        out_info[0] = dyn_blocks;
        out_info[1] = oc[0]; // last outer_vt
        out_info[2] = oc[1]; // last outer_ee
        out_info[3] = oc[5]; // overflow flag
    }
};

} // namespace nedo_cuda

extern "C" {

void* cuda_engine_create() { return new nedo_cuda::CudaClothEngine(); }
void cuda_engine_destroy(void* p) { delete static_cast<nedo_cuda::CudaClothEngine*>(p); }

void cuda_engine_init(
    void* p, int v_cnt, int f_cnt, int e_cnt, int h_cnt,
    const float* rest_xyz, const float* v_mass, const uint8_t* v_pin,
    const int32_t* f_idx, const float* dm_in, const float* f_area,
    const int32_t* h_idx, const float* b_weight, const int32_t* e_idx,
    const int32_t* vt_fo, const int32_t* vt_ft, int vt_fnnz,
    const int32_t* ee_fo, const int32_t* ee_ft, int ee_fnnz,
    int n_st, const int32_t* st_idx, const float* st_rat, float st_k,
    int n_at, const int32_t* at_ids, const float* at_tgt_xyz, float at_k,
    int b_verts, int n_comps, const int32_t* comp_f_off, const int32_t* comp_faces,
    const float* init_body_xyz,
    float p_dt, float p_grav, float p_damp,
    float p_tri_ke, float p_tri_ka, float p_b_rad, float p_b_k, float p_b_fric,
    float p_c_rad, float p_c_k, float p_c_fric, float p_fric_eps,
    float p_q_rad, float p_gamma, float p_edge_eps, float p_max_disp, int p_use_dat
) {
    static_cast<nedo_cuda::CudaClothEngine*>(p)->init(
        v_cnt, f_cnt, e_cnt, h_cnt,
        rest_xyz, v_mass, v_pin, f_idx, dm_in, f_area, h_idx, b_weight, e_idx,
        vt_fo, vt_ft, vt_fnnz, ee_fo, ee_ft, ee_fnnz,
        n_st, st_idx, st_rat, st_k, n_at, at_ids, at_tgt_xyz, at_k,
        b_verts, n_comps, comp_f_off, comp_faces, init_body_xyz,
        p_dt, p_grav, p_damp, p_tri_ke, p_tri_ka, p_b_rad, p_b_k, p_b_fric,
        p_c_rad, p_c_k, p_c_fric, p_fric_eps, p_q_rad, p_gamma, p_edge_eps, p_max_disp, p_use_dat
    );
}

void cuda_engine_set_tets(
    void* p, int n_tets, const int32_t* tets, const float* tet_dm_inv,
    const float* tet_vol_scaled, float tet_mu, float tet_lam, int predictor_gravity
) {
    static_cast<nedo_cuda::CudaClothEngine*>(p)->set_tets(
        n_tets, tets, tet_dm_inv, tet_vol_scaled, tet_mu, tet_lam, predictor_gravity
    );
}

void cuda_engine_set_state_gpu(void* p, uint64_t pos_ptr, uint64_t vel_ptr) {
    static_cast<nedo_cuda::CudaClothEngine*>(p)->set_state_gpu(
        reinterpret_cast<const float*>(pos_ptr), reinterpret_cast<const float*>(vel_ptr)
    );
}

void cuda_engine_get_state_gpu(void* p, uint64_t pos_ptr, uint64_t vel_ptr) {
    static_cast<nedo_cuda::CudaClothEngine*>(p)->get_state_gpu(
        reinterpret_cast<float*>(pos_ptr), reinterpret_cast<float*>(vel_ptr)
    );
}

void cuda_engine_reset_stats(void* p) {
    static_cast<nedo_cuda::CudaClothEngine*>(p)->reset_stats();
}

void cuda_engine_set_early_exit(void* p, float tol) {
    static_cast<nedo_cuda::CudaClothEngine*>(p)->set_early_exit(tol);
}

void cuda_engine_step_many_gpu(
    void* p, int n_steps, uint64_t body_seq_ptr, uint64_t attach_seq_ptr,
    uint64_t pin_seq_ptr, int iterations
) {
    static_cast<nedo_cuda::CudaClothEngine*>(p)->step_many_gpu(
        n_steps, reinterpret_cast<const float*>(body_seq_ptr),
        reinterpret_cast<const float*>(attach_seq_ptr),
        reinterpret_cast<const float*>(pin_seq_ptr), iterations
    );
}

void cuda_engine_sync(void* p) {
    static_cast<nedo_cuda::CudaClothEngine*>(p)->sync();
}

void cuda_engine_get_stats(void* p, int64_t* out_cnt, int32_t* out_info, double* out_us) {
    static_cast<nedo_cuda::CudaClothEngine*>(p)->get_stats(out_cnt, out_info, out_us);
}

} // extern "C"
