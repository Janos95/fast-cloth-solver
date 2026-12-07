#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Create a new native CUDA cloth solver engine instance. */
void* cuda_engine_create(void);

/** Destroy a solver engine instance and release all GPU allocations. */
void cuda_engine_destroy(void* engine);

/**
 * Initialize cloth mesh topology, rest geometry, collision filters, optional
 * stitches/attachments, watertight body collider BVH, physics parameters,
 * and instantiate the 3-stream CUDA 12.8 conditional execution graph.
 */
void cuda_engine_init(
    void* engine,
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
    float dt, float gravity, float damping_rate,
    float tri_ke, float tri_ka,
    float body_radius, float body_stiffness, float body_friction,
    float cloth_radius, float cloth_stiffness, float cloth_friction,
    float friction_eps,
    float query_radius, float dat_gamma, float edge_eps,
    float max_vert_disp, int use_dat
);

/**
 * Optional: configure 3D Stable Neo-Hookean tetrahedral elasticity (disables cloth stretch/bend).
 * Call after cuda_engine_init and before the first step.
 * tet_dm_inv:     float[9 * n_tets] (row-major 3x3 D_m^{-1} per tet)
 * tet_vol_scaled: float[n_tets] (rest volume * optional per-tet stiffness scale)
 */
void cuda_engine_set_tets(
    void* engine,
    int n_tets,
    const int32_t* tets,
    const float* tet_dm_inv,
    const float* tet_vol_scaled,
    float tet_mu,
    float tet_lam,
    int predictor_gravity
);

/** Upload cloth/tet positions and velocities from device pointers (float[3 * V]). */
void cuda_engine_set_state_gpu(void* engine, uint64_t pos_ptr, uint64_t vel_ptr);

/** Download positions and velocities to device pointers (float[3 * V]) and sync. */
void cuda_engine_get_state_gpu(void* engine, uint64_t pos_ptr, uint64_t vel_ptr);

/** Reset GPU-side performance counters. */
void cuda_engine_reset_stats(void* engine);

/** Enable adaptive early exit when 0.5 * g^T D^{-1} g < tol (0.0 disables). */
void cuda_engine_set_early_exit(void* engine, float tol);

/**
 * Execute n_steps substeps asynchronously on GPU via the compiled CUDA conditional graph.
 * body_seq_ptr:   device float[(n_steps + 1) * n_bverts * 3] or 0.
 * attach_seq_ptr: device float[n_steps * n_attach * 3] or 0.
 * pin_seq_ptr:    device float[n_steps * n_pins * 3] or 0.
 * iterations:     maximum CB-LBFGS iterations per substep (K).
 */
void cuda_engine_step_many_gpu(
    void* engine, int n_steps,
    uint64_t body_seq_ptr, uint64_t attach_seq_ptr, uint64_t pin_seq_ptr,
    int iterations
);

/** Synchronize the solver's primary CUDA stream. */
void cuda_engine_sync(void* engine);

/**
 * Read GPU counters:
 * out_cnt[5]:  [substeps, outer_refreshes, inner_refreshes, pred_inside_hits, total_iters]
 * out_info[4]: [dyn_blocks, last_outer_vt, last_outer_ee, overflow_flag]
 * out_us[9]:   reserved timing slots
 */
void cuda_engine_get_stats(void* engine, int64_t* out_cnt, int32_t* out_info, double* out_us);

#ifdef __cplusplus
}
#endif
