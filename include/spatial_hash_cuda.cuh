#pragma once
#include "math_cuda.cuh"
#include <cstdint>

namespace nedo_cuda {

constexpr int HASH_DIM = 32;
constexpr int HASH_MASK = 31;
constexpr int HASH_CELLS = 32768; // 32^3 = 128 KB -> 100% L2-resident on RTX 4070 Ti SUPER!

__device__ __forceinline__ bool csr_contains_dev(const int32_t* off, const int32_t* tgt, int row, int key) {
    int lo = __ldg(off + row);
    int hi = __ldg(off + row + 1);
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        int v = __ldg(tgt + mid);
        if (v == key) return true;
        if (v < key) lo = mid + 1;
        else hi = mid;
    }
    return false;
}

// Pass 1: compute primitive centers + AABBs + global max extent
__global__ void hash_prim_prep_kernel(
    int N, int K,
    const Vec3* x,
    const int32_t* prims,
    float* cx, float* cy, float* cz,
    AABB6* u_aabb,
    int32_t* max_ext_i32
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float ext = 0.0f;
    if (i < N) {
        Vec3 a = ld_vec3(x, prims[K * i]);
        Vec3 b = ld_vec3(x, prims[K * i + 1]);
        Vec3 lo = vmin(a, b), hi = vmax(a, b);
        if (K == 3) {
            Vec3 c = ld_vec3(x, prims[K * i + 2]);
            lo = vmin(lo, c);
            hi = vmax(hi, c);
        }
        cx[i] = 0.5f * (lo.x + hi.x);
        cy[i] = 0.5f * (lo.y + hi.y);
        cz[i] = 0.5f * (lo.z + hi.z);
        st_aabb6(u_aabb, i, lo.x, lo.y, lo.z, 0.0f, hi.x, hi.y, hi.z);
        ext = max_comp(hi - lo);
    }
    // Warp-level max reduction -> 32x fewer global atomics!
    for (int off = 16; off > 0; off >>= 1) {
        ext = fmaxf(ext, __shfl_xor_sync(0xFFFFFFFF, ext, off));
    }
    if ((threadIdx.x & 31) == 0 && ext > 0.0f) {
        atomicMax(max_ext_i32, __float_as_int(ext));
    }
}

// Pass 2: hash keys + 32^3 histogram
__global__ void hash_keys_hist_kernel(
    int N, float radius, int pair_margin,
    const float* cx, const float* cy, const float* cz,
    const int32_t* max_ext_i32,
    int32_t* keys,
    int32_t* cell_counts,
    float* inv_cell_out
) {
    float ext = __int_as_float(*max_ext_i32);
    float bound = pair_margin ? ext : (0.5f * ext);
    float inv_cell = 1.0f / ((radius + bound) * 1.001f + 1.0e-6f);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) *inv_cell_out = inv_cell;
    if (i >= N) return;
    int kx = ((int)floorf(cx[i] * inv_cell)) & HASH_MASK;
    int ky = ((int)floorf(cy[i] * inv_cell)) & HASH_MASK;
    int kz = ((int)floorf(cz[i] * inv_cell)) & HASH_MASK;
    int key = kx + (ky << 5) + (kz << 10);
    keys[i] = key;
    atomicAdd(&cell_counts[key], 1);
}

// Pass 3a: 32 blocks x 256 threads scan 32,768 cell_counts (4 cells/thread = 1024 cells/block)
__global__ void hash_prefix_block_kernel(
    const int32_t* cell_counts,
    int32_t* cell_offsets,
    int32_t* block_sums
) {
    __shared__ int32_t smem[256];
    int tid = threadIdx.x;
    int base = blockIdx.x * 1024 + tid * 4;
    int c0 = cell_counts[base + 0];
    int c1 = cell_counts[base + 1];
    int c2 = cell_counts[base + 2];
    int c3 = cell_counts[base + 3];
    int sum4 = c0 + c1 + c2 + c3;
    smem[tid] = sum4;
    __syncthreads();

    // Hillis-Steele inclusive scan over 256 threads
    for (int off = 1; off < 256; off <<= 1) {
        int v = (tid >= off) ? smem[tid - off] : 0;
        __syncthreads();
        smem[tid] += v;
        __syncthreads();
    }
    int excl = (tid > 0) ? smem[tid - 1] : 0;
    cell_offsets[base + 0] = excl;
    cell_offsets[base + 1] = excl + c0;
    cell_offsets[base + 2] = excl + c0 + c1;
    cell_offsets[base + 3] = excl + c0 + c1 + c2;
    if (tid == 255) block_sums[blockIdx.x] = smem[255];
}

// Pass 3b: 1 warp scans 32 block_sums + writes cell_offsets[32768]
__global__ void hash_prefix_top_kernel(int32_t* block_sums, int32_t* cell_offsets) {
    int tid = threadIdx.x; // 0..31
    int v = block_sums[tid];
    int inc = v;
    for (int off = 1; off < 32; off <<= 1) {
        int n = __shfl_up_sync(0xFFFFFFFF, inc, off);
        if (tid >= off) inc += n;
    }
    block_sums[tid] = inc - v;
    if (tid == 31) cell_offsets[HASH_CELLS] = inc;
}

// Pass 3c: 32 blocks add block_sums, initialize cell_cursors, and pre-zero cell_counts!
__global__ void hash_prefix_add_kernel(
    const int32_t* block_sums,
    int32_t* cell_offsets,
    int32_t* cell_cursors,
    int32_t* cell_counts
) {
    int add = block_sums[blockIdx.x];
    int base = blockIdx.x * 1024 + threadIdx.x * 4;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int o = cell_offsets[base + k] + add;
        cell_offsets[base + k] = o;
        cell_cursors[base + k] = o;
        cell_counts[base + k] = 0;
    }
}

// Pass 4: atomic counting-sort scatter + pack vertices inside p0.w/p1.w/p2.w (2x less bandwidth!)
__global__ void hash_scatter_pack_kernel(
    int N, int K,
    const Vec3* x,
    const int32_t* prims,
    const int32_t* keys,
    const AABB6* u_aabb,
    int32_t* cell_cursors,
    int32_t* order,
    int32_t* p_v0, int32_t* p_v1, int32_t* p_v2,
    Vec3* p_p0, Vec3* p_p1, Vec3* p_p2,
    AABB6* p_aabb
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int dst = atomicAdd(&cell_cursors[keys[i]], 1);
    order[dst] = i;
    int v0 = prims[K * i], v1 = prims[K * i + 1];
    st_vec3_i32w(p_p0, dst, ld_vec3_ro(x, v0), v0);
    st_vec3_i32w(p_p1, dst, ld_vec3_ro(x, v1), v1);
    if (K == 3) {
        int v2 = prims[K * i + 2];
        p_v0[dst] = v0; p_v1[dst] = v1; p_v2[dst] = v2;
        st_vec3_i32w(p_p2, dst, ld_vec3_ro(x, v2), v2);
        float4 blo, bhi;
        ld_aabb6_ro(u_aabb, i, blo, bhi);
        st_aabb6(p_aabb, dst, blo.x, blo.y, blo.z, 0.0f, bhi.x, bhi.y, bhi.z);
    }
}

// =========================================================================
// Pass 5A: 1-Warp-Per-Vertex VT Spatial Hash Query with __ballot_sync + __popc!
// Directly emits compacted PairI32 into outer_vt (ZERO intermediate targets matrix or pack!)
// =========================================================================

__global__ __launch_bounds__(256, 4)
void hash_query_vt_warp_kernel(
    int N_query,
    const int32_t* query_verts, // nullable: if non-null, v = query_verts[warp_id]
    const Vec3* x,
    const float* inv_cell_ptr,
    const int32_t* cell_offsets,
    const int32_t* f_order,
    const int32_t* f_v0, const int32_t* f_v1, const int32_t* f_v2,
    const Vec3* f_p0, const Vec3* f_p1, const Vec3* f_p2,
    const AABB6* f_aabb,
    const int32_t* filt_off, const int32_t* filt_tgt,
    float radius,
    int32_t cap,
    PairI32* out_pairs,
    int32_t* out_count
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= N_query) return;

    const int v = (query_verts != nullptr) ? __ldg(query_verts + warp_id) : warp_id;
    const Vec3 pv = ld_vec3(x, v);
    const float inv_cell = *inv_cell_ptr;
    const int cx = ((int)floorf(pv.x * inv_cell)) & HASH_MASK;
    const int cy = ((int)floorf(pv.y * inv_cell)) & HASH_MASK;
    const int cz = ((int)floorf(pv.z * inv_cell)) & HASH_MASK;
    const int sx = (cx - 1) & HASH_MASK;
    const float r2 = radius * radius;
    const float r2_aabb = (radius + 1.0e-5f) * (radius + 1.0e-5f);
    const int nspan = (sx <= HASH_DIM - 3) ? 1 : 2;
    const int sx_hi0 = (sx + 3 < HASH_DIM) ? (sx + 3) : HASH_DIM;
    const int sx_hi1 = sx + 3 - HASH_DIM;

    for (int dz = -1; dz <= 1; ++dz) {
        int zbase = ((cz + dz) & HASH_MASK) << 10;
        for (int dy = -1; dy <= 1; ++dy) {
            int base = zbase | (((cy + dy) & HASH_MASK) << 5);
            for (int sp = 0; sp < nspan; ++sp) {
                int lo = (sp == 0) ? __ldg(cell_offsets + base + sx) : __ldg(cell_offsets + base);
                int hi = (sp == 0) ? __ldg(cell_offsets + base + sx_hi0) : __ldg(cell_offsets + base + sx_hi1);
                for (int p_base = lo; p_base < hi; p_base += 32) {
                    int row = p_base + lane;
                    bool hit = (row < hi);
                    if (hit) {
                        float4 blo, bhi;
                        ld_aabb6(f_aabb, row, blo, bhi);
                        hit = (aabb6_point_dist_sq(blo, bhi, pv) < r2_aabb);
                    }
                    if (!__any_sync(0xFFFFFFFF, hit)) continue;

                    if (hit) {
                        int fv0 = __ldg(f_v0 + row);
                        int fv1 = __ldg(f_v1 + row);
                        int fv2 = __ldg(f_v2 + row);
                        hit = (v != fv0 && v != fv1 && v != fv2);
                    }
                    if (!__any_sync(0xFFFFFFFF, hit)) continue;

                    int face_id = -1;
                    if (hit) {
                        face_id = __ldg(f_order + row);
                        hit = !csr_contains_dev(filt_off, filt_tgt, v, face_id);
                    }
                    if (!__any_sync(0xFFFFFFFF, hit)) continue;

                    if (hit) {
                        Vec3 a = ld_vec3(f_p0, row);
                        Vec3 b = ld_vec3(f_p1, row);
                        Vec3 c = ld_vec3(f_p2, row);
                        hit = (triangle_dist_sq(pv, a, b, c) < r2);
                    }
                    unsigned hm = __ballot_sync(0xFFFFFFFF, hit);
                    if (hm != 0u) {
                        int n_hits = __popc(hm);
                        int dst_base = 0;
                        if (lane == 0) dst_base = atomicAdd(out_count, n_hits);
                        dst_base = __shfl_sync(0xFFFFFFFF, dst_base, 0);
                        int rank = __popc(hm & ((1u << lane) - 1u));
                        int dst = dst_base + rank;
                        if (hit && dst < cap) out_pairs[dst] = {v, face_id};
                    }
                }
            }
        }
    }
}

// =========================================================================
// Pass 5B: 1-Warp-Per-Edge EE Spatial Hash Query with __ballot_sync + __popc!
// =========================================================================

__global__ __launch_bounds__(256, 4)
void hash_query_ee_warp_kernel(
    int E,
    const int32_t* e_order,
    const int32_t* e_keys,
    const int32_t* cell_offsets,
    const int32_t* e_v0, const int32_t* e_v1,
    const Vec3* e_p0, const Vec3* e_p1,
    const AABB6* e_aabb,
    const int32_t* filt_off, const int32_t* filt_tgt,
    float radius,
    float edge_eps,
    int32_t cap,
    PairI32* out_pairs,
    int32_t* out_count
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= E) return;

    const int row = warp_id;
    const int src = __ldg(e_order + row);
    const int key = __ldg(e_keys + src);
    const int cx = key & HASH_MASK;
    const int cy = (key >> 5) & HASH_MASK;
    const int cz = (key >> 10) & HASH_MASK;
    const int sx = (cx - 1) & HASH_MASK;
    const float4 ap0 = ld_vec3_f4_ro(e_p0, row);
    const float4 ap1 = ld_vec3_f4_ro(e_p1, row);
    const int a0 = __float_as_int(ap0.w), a1 = __float_as_int(ap1.w);
    const Vec3 pa0{ap0.x, ap0.y, ap0.z}, pa1{ap1.x, ap1.y, ap1.z};
    const float4 alo = make_float4(fminf(ap0.x, ap1.x), fminf(ap0.y, ap1.y), fminf(ap0.z, ap1.z), 0.0f);
    const float4 ahi = make_float4(fmaxf(ap0.x, ap1.x), fmaxf(ap0.y, ap1.y), fmaxf(ap0.z, ap1.z), 0.0f);

    const float r2 = radius * radius;
    const float r2_aabb = (radius + 1.0e-5f) * (radius + 1.0e-5f);
    const int nspan = (sx <= HASH_DIM - 3) ? 1 : 2;
    const int sx_hi0 = (sx + 3 < HASH_DIM) ? (sx + 3) : HASH_DIM;
    const int sx_hi1 = sx + 3 - HASH_DIM;

    for (int dz = -1; dz <= 1; ++dz) {
        int zbase = ((cz + dz) & HASH_MASK) << 10;
        for (int dy = -1; dy <= 1; ++dy) {
            int base = zbase | (((cy + dy) & HASH_MASK) << 5);
            for (int sp = 0; sp < nspan; ++sp) {
                int lo = (sp == 0) ? __ldg(cell_offsets + base + sx) : __ldg(cell_offsets + base);
                int hi = (sp == 0) ? __ldg(cell_offsets + base + sx_hi0) : __ldg(cell_offsets + base + sx_hi1);
                if (hi <= row + 1) continue;
                if (lo <= row) lo = row + 1;
                for (int p_base = lo; p_base < hi; p_base += 32) {
                    int orow = p_base + lane;
                    bool hit = (orow < hi);
                    Vec3 pb0, pb1;
                    if (hit) {
                        float4 bp0 = ld_vec3_f4_ro(e_p0, orow);
                        float4 bp1 = ld_vec3_f4_ro(e_p1, orow);
                        float4 blo = make_float4(fminf(bp0.x, bp1.x), fminf(bp0.y, bp1.y), fminf(bp0.z, bp1.z), 0.0f);
                        float4 bhi = make_float4(fmaxf(bp0.x, bp1.x), fmaxf(bp0.y, bp1.y), fmaxf(bp0.z, bp1.z), 0.0f);
                        int b0 = __float_as_int(bp0.w), b1 = __float_as_int(bp1.w);
                        hit = (aabb6_dist_sq(alo, ahi, blo, bhi) < r2_aabb) &&
                              (a0 != b0 && a0 != b1 && a1 != b0 && a1 != b1);
                        pb0 = {bp0.x, bp0.y, bp0.z};
                        pb1 = {bp1.x, bp1.y, bp1.z};
                    }
                    if (!__any_sync(0xFFFFFFFF, hit)) continue;

                    int other_e = -1;
                    if (hit) {
                        other_e = __ldg(e_order + orow);
                        int e_lo = (src < other_e) ? src : other_e;
                        int e_hi = (src < other_e) ? other_e : src;
                        hit = !csr_contains_dev(filt_off, filt_tgt, e_lo, e_hi);
                    }
                    if (!__any_sync(0xFFFFFFFF, hit)) continue;

                    if (hit) {
                        hit = (segment_dist_sq(pa0, pa1, pb0, pb1, edge_eps) < r2);
                    }
                    unsigned hm = __ballot_sync(0xFFFFFFFF, hit);
                    if (hm != 0u) {
                        int n_hits = __popc(hm);
                        int dst_base = 0;
                        if (lane == 0) dst_base = atomicAdd(out_count, n_hits);
                        dst_base = __shfl_sync(0xFFFFFFFF, dst_base, 0);
                        int rank = __popc(hm & ((1u << lane) - 1u));
                        int dst = dst_base + rank;
                        if (hit && dst < cap) out_pairs[dst] = {src, other_e};
                    }
                }
            }
        }
    }
}

} // namespace nedo_cuda
