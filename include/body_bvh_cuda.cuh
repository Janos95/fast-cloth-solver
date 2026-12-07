#pragma once
#include "math_cuda.cuh"
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace nedo_cuda {

struct alignas(16) BVHNode {
    float lox, loy, loz;
    int32_t left_or_start;  // >= 0: left child; < 0: -(start + 1)
    float hix, hiy, hiz;
    int32_t right_or_count; // >= 0: right child or leaf prim count

    __host__ __device__ __forceinline__ bool is_leaf() const { return left_or_start < 0; }
    __host__ __device__ __forceinline__ int leaf_start() const { return -(left_or_start + 1); }
};

__device__ __forceinline__ float bvh_node_dist_sq(const BVHNode& nd, const Vec3& p) {
    float gx = fmaxf(0.0f, fmaxf(nd.lox - p.x, p.x - nd.hix));
    float gy = fmaxf(0.0f, fmaxf(nd.loy - p.y, p.y - nd.hiy));
    float gz = fmaxf(0.0f, fmaxf(nd.loz - p.z, p.z - nd.hiz));
    return fmaf(gx, gx, fmaf(gy, gy, gz * gz));
}

__device__ __forceinline__ void ld_bvh_node_ro(const BVHNode* ptr, int i, float4& lo, float4& hi) {
    const float4* p = reinterpret_cast<const float4*>(ptr + i);
    lo = __ldg(p);
    hi = __ldg(p + 1);
}

__device__ __forceinline__ float bvh_f4_dist_sq(const float4& lo, const float4& hi, const Vec3& p) {
    float gx = fmaxf(0.0f, fmaxf(lo.x - p.x, p.x - hi.x));
    float gy = fmaxf(0.0f, fmaxf(lo.y - p.y, p.y - hi.y));
    float gz = fmaxf(0.0f, fmaxf(lo.z - p.z, p.z - hi.z));
    return fmaf(gx, gx, fmaf(gy, gy, gz * gz));
}

// Per-component metadata uploaded to GPU
struct BodyCompDesc {
    int32_t face_offset;    // start in global comp_faces (tri indices = 3*f)
    int32_t num_faces;
    int32_t node_offset;    // start in global bvh_nodes
    int32_t num_nodes;
    int32_t leaf_offset;    // start in global leaf_node_ids
    int32_t num_leaves;
    int32_t prim_offset;    // start in global prim_order
    int32_t vert_offset;    // start in global comp_vert_ids
    int32_t num_verts;
    int32_t root_node;      // always node_offset
};

// Host-side BVH builder (exact median-split tree, built once at init)
struct HostBodyBuilder {
    std::vector<BodyCompDesc> descs;
    std::vector<int32_t> faces;           // 3 * total_faces
    std::vector<int32_t> edge_other_face; // 3 * total_faces (local face id within comp, -1 if open)
    std::vector<BVHNode> nodes;
    std::vector<int32_t> node_parent;     // local parent index (-1 for root)
    std::vector<int32_t> leaf_nodes;      // local node indices of leaves
    std::vector<int32_t> prim_order;      // local face indices
    std::vector<int32_t> comp_verts;      // unique global body vertex ids per comp

    void build(int n_comps, const int32_t* comp_f_off, const int32_t* comp_faces,
               int total_body_verts, const float* init_body_xyz) {
        descs.clear(); faces.clear(); edge_other_face.clear();
        nodes.clear(); node_parent.clear(); leaf_nodes.clear();
        prim_order.clear(); comp_verts.clear();

        auto get_p = [&](int v) -> Vec3 {
            return {init_body_xyz[3*v], init_body_xyz[3*v+1], init_body_xyz[3*v+2]};
        };

        for (int c = 0; c < n_comps; ++c) {
            int f_start = comp_f_off[c];
            int f_end = comp_f_off[c + 1];
            int nf = f_end - f_start;

            BodyCompDesc d{};
            d.face_offset = (int32_t)(faces.size() / 3);
            d.num_faces = nf;
            d.node_offset = (int32_t)nodes.size();
            d.leaf_offset = (int32_t)leaf_nodes.size();
            d.prim_offset = (int32_t)prim_order.size();
            d.vert_offset = (int32_t)comp_verts.size();
            d.root_node = d.node_offset;

            std::vector<int32_t> c_faces(comp_faces + 3 * f_start, comp_faces + 3 * f_end);
            faces.insert(faces.end(), c_faces.begin(), c_faces.end());

            // Unique vertices in this component
            std::vector<uint8_t> seen(total_body_verts, 0);
            for (int i = 0; i < 3 * nf; ++i) {
                int v = c_faces[i];
                if (!seen[v]) { seen[v] = 1; comp_verts.push_back(v); }
            }
            d.num_verts = (int32_t)comp_verts.size() - d.vert_offset;

            // Edge adjacency for watertight pseudonormals
            std::vector<int32_t> eof(3 * nf, -1);
            std::unordered_map<uint64_t, int32_t> emap;
            emap.reserve(3 * nf);
            auto ekey = [](int a, int b) -> uint64_t {
                if (a > b) std::swap(a, b);
                return (uint64_t(uint32_t(a)) << 32) | uint64_t(uint32_t(b));
            };
            for (int f = 0; f < nf; ++f) {
                int tri[3] = {c_faces[3*f], c_faces[3*f+1], c_faces[3*f+2]};
                for (int e = 0; e < 3; ++e) {
                    uint64_t k = ekey(tri[e], tri[(e + 1) % 3]);
                    auto it = emap.find(k);
                    if (it == emap.end()) emap[k] = 3 * f + e;
                    else {
                        int prev = it->second;
                        eof[prev] = f;
                        eof[3 * f + e] = prev / 3;
                    }
                }
            }
            edge_other_face.insert(edge_other_face.end(), eof.begin(), eof.end());

            // Build local BVH
            std::vector<Vec3> lo(nf), hi(nf), cent(nf);
            std::vector<int32_t> order(nf);
            for (int f = 0; f < nf; ++f) {
                order[f] = f;
                Vec3 a = get_p(c_faces[3*f]), b = get_p(c_faces[3*f+1]), q = get_p(c_faces[3*f+2]);
                lo[f] = vmin(a, vmin(b, q));
                hi[f] = vmax(a, vmax(b, q));
                cent[f] = (lo[f] + hi[f]) * 0.5f;
            }
            std::vector<BVHNode> loc_nodes;
            std::vector<int32_t> loc_parent;
            loc_nodes.reserve(2 * nf);
            loc_parent.reserve(2 * nf);

            auto build_rec = [&](auto&& self, int s, int e, int par) -> int32_t {
                int32_t idx = (int32_t)loc_nodes.size();
                loc_nodes.emplace_back();
                loc_parent.push_back(par);
                Vec3 blo(1e30f), bhi(-1e30f), clo(1e30f), chi(-1e30f);
                for (int i = s; i < e; ++i) {
                    int p = order[i];
                    blo = vmin(blo, lo[p]); bhi = vmax(bhi, hi[p]);
                    clo = vmin(clo, cent[p]); chi = vmax(chi, cent[p]);
                }
                loc_nodes[idx].lox = blo.x; loc_nodes[idx].loy = blo.y; loc_nodes[idx].loz = blo.z;
                loc_nodes[idx].hix = bhi.x; loc_nodes[idx].hiy = bhi.y; loc_nodes[idx].hiz = bhi.z;
                int cnt = e - s;
                if (cnt <= 4) {
                    loc_nodes[idx].left_or_start = -(s + 1);
                    loc_nodes[idx].right_or_count = cnt;
                    return idx;
                }
                Vec3 ext = chi - clo;
                int axis = 0;
                if (ext.y > ext.x) axis = 1;
                if (ext.z > (&ext.x)[axis]) axis = 2;
                int mid = (s + e) >> 1;
                if ((&ext.x)[axis] > 1e-12f) {
                    std::nth_element(order.begin() + s, order.begin() + mid, order.begin() + e,
                        [&](int a, int b) { return (&cent[a].x)[axis] < (&cent[b].x)[axis]; });
                }
                int32_t lc = self(self, s, mid, idx);
                int32_t rc = self(self, mid, e, idx);
                loc_nodes[idx].left_or_start = lc;
                loc_nodes[idx].right_or_count = rc;
                return idx;
            };
            if (nf > 0) build_rec(build_rec, 0, nf, -1);

            for (int i = 0; i < (int)loc_nodes.size(); ++i) {
                if (loc_nodes[i].is_leaf()) leaf_nodes.push_back(i);
            }
            d.num_nodes = (int32_t)loc_nodes.size();
            d.num_leaves = (int32_t)leaf_nodes.size() - d.leaf_offset;

            nodes.insert(nodes.end(), loc_nodes.begin(), loc_nodes.end());
            node_parent.insert(node_parent.end(), loc_parent.begin(), loc_parent.end());
            prim_order.insert(prim_order.end(), order.begin(), order.end());
            descs.push_back(d);
        }
    }
};

// =========================================================================
// GPU Body BVH Refit + Angle-Weighted Pseudonormal + Safe-Ball Query Kernels
// =========================================================================

__global__ void body_check_motion_step_kernel(
    int n_bverts,
    const float* const* body_seq_ptr,
    const int32_t* step_idx_ptr,
    Vec3* body_prev_built,
    Vec3* body_next,
    Vec3* body_curr,
    int32_t* any_moved
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_bverts) {
        const float* seq = *body_seq_ptr;
        Vec3 bn;
        if (seq != nullptr) {
            int s = *step_idx_ptr;
            const float* b_curr_xyz = seq + (size_t)s * (size_t)n_bverts * 3;
            const float* b_next_xyz = seq + (size_t)(s + 1) * (size_t)n_bverts * 3;
            Vec3 bc = {b_curr_xyz[3*i], b_curr_xyz[3*i+1], b_curr_xyz[3*i+2]};
            bn = {b_next_xyz[3*i], b_next_xyz[3*i+1], b_next_xyz[3*i+2]};
            st_vec3(body_curr, i, bc);
            st_vec3(body_next, i, bn);
        } else {
            bn = ld_vec3(body_next, i);
            st_vec3(body_curr, i, bn);
        }
        Vec3 prev = ld_vec3(body_prev_built, i);
        if (length_sq(bn - prev) > 0.0f) {
            atomicOr(any_moved, 1);
        }
    }
}

__global__ void body_zero_disp_kernel(int n_comps, float* comp_disp) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < n_comps) comp_disp[c] = 0.0f;
}

__global__ void body_check_motion_kernel(
    int n_bverts, int n_comps,
    const BodyCompDesc* descs,
    const int32_t* comp_verts,
    const float* b_next_xyz,
    Vec3* body_prev_built,
    Vec3* body_next,
    Vec3* body_curr,
    const float* b_curr_xyz,
    float* comp_disp,
    int32_t* any_moved,
    Vec3* vert_normals
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_bverts) {
        Vec3 bc = {b_curr_xyz[3*i], b_curr_xyz[3*i+1], b_curr_xyz[3*i+2]};
        Vec3 bn = {b_next_xyz[3*i], b_next_xyz[3*i+1], b_next_xyz[3*i+2]};
        st_vec3(body_curr, i, bc);
        st_vec3(body_next, i, bn);
        Vec3 prev = ld_vec3(body_prev_built, i);
        float d2 = length_sq(bn - prev);
        if (d2 > 0.0f) {
            atomicOr(any_moved, 1);
        }
    }
}

__global__ void body_comp_disp_kernel(
    int n_comps,
    const BodyCompDesc* descs,
    const int32_t* comp_verts,
    const Vec3* body_next,
    Vec3* body_prev_built,
    Vec3* vert_normals,
    float* comp_disp,
    const int32_t* any_moved
) {
    if (*any_moved == 0) {
        int c = blockIdx.x * blockDim.x + threadIdx.x;
        if (c < n_comps) comp_disp[c] = 0.0f;
        return;
    }
    int c = blockIdx.x;
    if (c >= n_comps) return;
    BodyCompDesc d = descs[c];
    float local_max2 = 0.0f;
    for (int k = threadIdx.x; k < d.num_verts; k += blockDim.x) {
        int v = comp_verts[d.vert_offset + k];
        Vec3 bn = ld_vec3(body_next, v);
        Vec3 bp = ld_vec3(body_prev_built, v);
        float d2 = length_sq(bn - bp);
        if (d2 > local_max2) local_max2 = d2;
        st_vec3(body_prev_built, v, bn);
        st_vec3(vert_normals, v, {0.0f, 0.0f, 0.0f});
    }
    // Block max reduction
    __shared__ float smax[256];
    smax[threadIdx.x] = local_max2;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smax[threadIdx.x] = fmaxf(smax[threadIdx.x], smax[threadIdx.x + s]);
        __syncthreads();
    }
    if (threadIdx.x == 0) comp_disp[c] = sqrtf(smax[0]);
}

__global__ void body_face_normals_kernel(
    int total_faces,
    const int32_t* faces,
    const Vec3* body_next,
    Vec3* face_normals,
    Vec3* vert_normals,
    AABB6* face_boxes,
    const int32_t* any_moved
) {
    if (*any_moved == 0) return;
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= total_faces) return;
    int i0 = faces[3*f], i1 = faces[3*f+1], i2 = faces[3*f+2];
    Vec3 a = ld_vec3(body_next, i0);
    Vec3 b = ld_vec3(body_next, i1);
    Vec3 c = ld_vec3(body_next, i2);
    Vec3 lo = vmin(a, vmin(b, c));
    Vec3 hi = vmax(a, vmax(b, c));
    st_aabb6(face_boxes, f, lo.x, lo.y, lo.z, 0.0f, hi.x, hi.y, hi.z);

    Vec3 ab = b - a, ac = c - a, bc = c - b;
    Vec3 cr = cross(ab, ac);
    float cl = length(cr);
    Vec3 fn = (cl > 1e-12f) ? (cr / cl) : Vec3(0.0f, 1.0f, 0.0f);
    st_vec3(face_normals, f, fn);

    float lab = fmaxf(length(ab), 1e-12f);
    float lac = fmaxf(length(ac), 1e-12f);
    float lbc = fmaxf(length(bc), 1e-12f);
    float w0 = acosf(clampf(dot(ab, ac) / (lab * lac), -1.0f, 1.0f));
    float w1 = acosf(clampf(dot(-ab, bc) / (lab * lbc), -1.0f, 1.0f));
    float w2 = fmaxf(0.0f, 3.1415926535f - w0 - w1);
    atomicAddVec3(vert_normals, i0, fn * w0);
    atomicAddVec3(vert_normals, i1, fn * w1);
    atomicAddVec3(vert_normals, i2, fn * w2);
}

// Single-pass bottom-up GPU BVH refit using atomic arrival counter!
__global__ void body_bvh_refit_bottomup_kernel(
    int n_comps,
    const BodyCompDesc* descs,
    const int32_t* leaf_nodes,
    const int32_t* prim_order,
    const int32_t* node_parent,
    const AABB6* face_boxes,
    BVHNode* nodes,
    int32_t* visited,
    const int32_t* any_moved
) {
    if (*any_moved == 0) return;
    int c = blockIdx.y;
    if (c >= n_comps) return;
    BodyCompDesc d = descs[c];
    int lid = blockIdx.x * blockDim.x + threadIdx.x;
    if (lid >= d.num_leaves) return;

    int loc_idx = leaf_nodes[d.leaf_offset + lid];
    BVHNode* c_nodes = nodes + d.node_offset;
    const int32_t* c_par = node_parent + d.node_offset;
    int32_t* c_vis = visited + d.node_offset;
    const int32_t* c_ord = prim_order + d.prim_offset;
    const AABB6* c_fbox = face_boxes + d.face_offset;

    // Refit leaf
    BVHNode& lf = c_nodes[loc_idx];
    int s = lf.leaf_start();
    int cnt = lf.right_or_count;
    float lox = 1e30f, loy = 1e30f, loz = 1e30f;
    float hix = -1e30f, hiy = -1e30f, hiz = -1e30f;
    for (int i = 0; i < cnt; ++i) {
        float4 blo, bhi;
        ld_aabb6(c_fbox, c_ord[s + i], blo, bhi);
        lox = fminf(lox, blo.x); loy = fminf(loy, blo.y); loz = fminf(loz, blo.z);
        hix = fmaxf(hix, bhi.x); hiy = fmaxf(hiy, bhi.y); hiz = fmaxf(hiz, bhi.z);
    }
    lf.lox = lox; lf.loy = loy; lf.loz = loz;
    lf.hix = hix; lf.hiy = hiy; lf.hiz = hiz;
    __threadfence();

    int cur = c_par[loc_idx];
    while (cur >= 0) {
        int prev = atomicAdd(&c_vis[cur], 1);
        if (prev == 0) return; // First child arrives -> exit; second child finishes parent!
        // Reset counter for next refit!
        c_vis[cur] = 0;
        BVHNode& nd = c_nodes[cur];
        const BVHNode& nl = c_nodes[nd.left_or_start];
        const BVHNode& nr = c_nodes[nd.right_or_count];
        nd.lox = fminf(nl.lox, nr.lox); nd.loy = fminf(nl.loy, nr.loy); nd.loz = fminf(nl.loz, nr.loz);
        nd.hix = fmaxf(nl.hix, nr.hix); nd.hiy = fmaxf(nl.hiy, nr.hiy); nd.hiz = fmaxf(nl.hiz, nr.hiz);
        __threadfence();
        cur = c_par[cur];
    }
}

__global__ __launch_bounds__(256, 4)
void body_query_safe_kernel(
    int V, int n_comps,
    const Vec3* cloth_pos,
    const Vec3* cloth_vel,
    Vec3* cloth_prev_q,
    float dt,
    float body_radius,
    float cull_r,
    const BodyCompDesc* descs,
    const BVHNode* nodes,
    const int32_t* prim_order,
    const int32_t* faces,
    const int32_t* edge_other_face,
    const Vec3* face_normals,
    const Vec3* vert_normals,
    const Vec3* body_curr,
    const Vec3* body_next,
    const float* comp_disp,
    Vec3* body_pt,
    Vec3* body_disp,
    Vec3* body_norm,
    float* body_safe_dist
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= V) return;
    Vec3 p = ld_vec3_ro(cloth_pos, i);
    Vec3 vel = ld_vec3_ro(cloth_vel, i);
    float v_step = length(vel) * dt;
    float active_r = body_radius + fmaxf(0.003f, 3.0f * v_step + 0.0015f);
    Vec3 prev_p = ld_vec3(cloth_prev_q, i);
    float disp_v = length(p - prev_p);
    st_vec3(cloth_prev_q, i, p);

    for (int c = 0; c < n_comps; ++c) {
        int slot = i * n_comps + c;
        float sd = body_safe_dist[slot];
        if (sd >= 0.0f) {
            float rem = sd - disp_v - comp_disp[c];
            if (rem > active_r) {
                body_safe_dist[slot] = rem;
                continue;
            }
        }
        BodyCompDesc d = descs[c];
        if (d.num_nodes == 0) {
            st_vec3(body_pt, slot, p - Vec3(0.0f, 1e8f, 0.0f));
            st_vec3(body_disp, slot, {0, 0, 0});
            st_vec3(body_norm, slot, {0, 1, 0});
            body_safe_dist[slot] = cull_r;
            continue;
        }
        const BVHNode* c_nodes = nodes + d.node_offset;
        float4 rlo, rhi;
        ld_bvh_node_ro(c_nodes, 0, rlo, rhi);
        float root_d2 = bvh_f4_dist_sq(rlo, rhi, p);
        float best_d2 = cull_r * cull_r;
        if (root_d2 > best_d2) {
            st_vec3(body_pt, slot, p - Vec3(0.0f, 1e8f, 0.0f));
            st_vec3(body_disp, slot, {0, 0, 0});
            st_vec3(body_norm, slot, {0, 1, 0});
            body_safe_dist[slot] = sqrtf(root_d2);
            continue;
        }

        const int32_t* c_ord = prim_order + d.prim_offset;
        const int32_t* c_faces = faces + 3 * d.face_offset;
        const int32_t* c_eof = edge_other_face + 3 * d.face_offset;
        const Vec3* c_fn = face_normals + d.face_offset;

        int32_t best_f = -1;
        Vec3 best_cl(0.0f), best_bary(0.0f);

        int32_t stk[20];
        int sp = 0;
        stk[sp++] = 0;
        while (sp > 0) {
            int nid = stk[--sp];
            float4 nlo, nhi;
            ld_bvh_node_ro(c_nodes, nid, nlo, nhi);
            int32_t los = __float_as_int(nlo.w);
            int32_t roc = __float_as_int(nhi.w);
            if (los < 0) {
                int s = -(los + 1);
                for (int k = 0; k < roc; ++k) {
                    int f = __ldg(c_ord + s + k);
                    Vec3 a = ld_vec3_ro(body_next, __ldg(c_faces + 3*f));
                    Vec3 b = ld_vec3_ro(body_next, __ldg(c_faces + 3*f + 1));
                    Vec3 q = ld_vec3_ro(body_next, __ldg(c_faces + 3*f + 2));
                    Vec3 bary;
                    Vec3 cl = triangle_closest_point(a, b, q, p, bary);
                    float d2 = length_sq(p - cl);
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_f = f;
                        best_cl = cl;
                        best_bary = bary;
                    }
                }
            } else {
                int l = los, r = roc;
                float4 llo, lhi, rlo2, rhi2;
                ld_bvh_node_ro(c_nodes, l, llo, lhi);
                ld_bvh_node_ro(c_nodes, r, rlo2, rhi2);
                float dl = bvh_f4_dist_sq(llo, lhi, p);
                float dr = bvh_f4_dist_sq(rlo2, rhi2, p);
                if (dl < dr) {
                    if (dr < best_d2 && sp < 20) stk[sp++] = r;
                    if (dl < best_d2 && sp < 20) stk[sp++] = l;
                } else {
                    if (dl < best_d2 && sp < 20) stk[sp++] = l;
                    if (dr < best_d2 && sp < 20) stk[sp++] = r;
                }
            }
        }

        if (best_f < 0) {
            st_vec3(body_pt, slot, p - Vec3(0.0f, 1e8f, 0.0f));
            st_vec3(body_disp, slot, {0, 0, 0});
            st_vec3(body_norm, slot, {0, 1, 0});
            body_safe_dist[slot] = cull_r;
            continue;
        }

        // Exact Baerentzen-Aanaes angle-weighted pseudonormal sign!
        int i0 = c_faces[3*best_f], i1 = c_faces[3*best_f+1], i2 = c_faces[3*best_f+2];
        const float eps = 1e-6f;
        Vec3 pn;
        if (best_bary.x > 1.0f - eps) pn = ld_vec3(vert_normals, i0);
        else if (best_bary.y > 1.0f - eps) pn = ld_vec3(vert_normals, i1);
        else if (best_bary.z > 1.0f - eps) pn = ld_vec3(vert_normals, i2);
        else if (best_bary.z <= eps) {
            int nb = c_eof[3*best_f + 0];
            pn = (nb >= 0) ? (ld_vec3(c_fn, best_f) + ld_vec3(c_fn, nb)) : ld_vec3(c_fn, best_f);
        } else if (best_bary.x <= eps) {
            int nb = c_eof[3*best_f + 1];
            pn = (nb >= 0) ? (ld_vec3(c_fn, best_f) + ld_vec3(c_fn, nb)) : ld_vec3(c_fn, best_f);
        } else if (best_bary.y <= eps) {
            int nb = c_eof[3*best_f + 2];
            pn = (nb >= 0) ? (ld_vec3(c_fn, best_f) + ld_vec3(c_fn, nb)) : ld_vec3(c_fn, best_f);
        } else {
            pn = ld_vec3(c_fn, best_f);
        }
        Vec3 rel = p - best_cl;
        float dist = sqrtf(best_d2);
        float sgn = (dot(rel, pn) >= 0.0f) ? 1.0f : -1.0f;
        float sdist = sgn * dist;
        Vec3 n = (dist > 1e-7f) ? (rel * (sgn / dist)) : ld_vec3(c_fn, best_f);

        Vec3 mot = (ld_vec3(body_next, i0) - ld_vec3(body_curr, i0)) * best_bary.x
                 + (ld_vec3(body_next, i1) - ld_vec3(body_curr, i1)) * best_bary.y
                 + (ld_vec3(body_next, i2) - ld_vec3(body_curr, i2)) * best_bary.z;
        st_vec3(body_pt, slot, best_cl);
        st_vec3(body_disp, slot, mot);
        st_vec3(body_norm, slot, n);
        body_safe_dist[slot] = (sdist > active_r) ? sdist : -1.0f;
    }
}

} // namespace nedo_cuda
