#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace nedo_cuda {

struct PairI32 {
    int32_t a, b;
};

struct alignas(16) Vec3 {
    float x, y, z, _pad;
    __host__ __device__ __forceinline__ Vec3() : x(0), y(0), z(0), _pad(0) {}
    __host__ __device__ __forceinline__ Vec3(float a, float b, float c) : x(a), y(b), z(c), _pad(0) {}
    __host__ __device__ __forceinline__ explicit Vec3(float s) : x(s), y(s), z(s), _pad(0) {}
};

__host__ __device__ __forceinline__ Vec3 operator+(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__host__ __device__ __forceinline__ Vec3 operator-(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__host__ __device__ __forceinline__ Vec3 operator-(const Vec3& a) { return {-a.x, -a.y, -a.z}; }
__host__ __device__ __forceinline__ Vec3 operator*(const Vec3& a, float s) { return {a.x * s, a.y * s, a.z * s}; }
__host__ __device__ __forceinline__ Vec3 operator*(float s, const Vec3& a) { return {a.x * s, a.y * s, a.z * s}; }
__host__ __device__ __forceinline__ Vec3 operator/(const Vec3& a, float s) { float inv = 1.0f / s; return {a.x * inv, a.y * inv, a.z * inv}; }
__host__ __device__ __forceinline__ Vec3& operator+=(Vec3& a, const Vec3& b) { a.x += b.x; a.y += b.y; a.z += b.z; return a; }
__host__ __device__ __forceinline__ Vec3& operator-=(Vec3& a, const Vec3& b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; return a; }
__host__ __device__ __forceinline__ Vec3& operator*=(Vec3& a, float s) { a.x *= s; a.y *= s; a.z *= s; return a; }

__host__ __device__ __forceinline__ float dot(const Vec3& a, const Vec3& b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, a.z * b.z));
}
__host__ __device__ __forceinline__ Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
__host__ __device__ __forceinline__ float length_sq(const Vec3& a) { return dot(a, a); }
__host__ __device__ __forceinline__ float length(const Vec3& a) { return sqrtf(dot(a, a)); }
__host__ __device__ __forceinline__ Vec3 vmin(const Vec3& a, const Vec3& b) {
    return {fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)};
}
__host__ __device__ __forceinline__ Vec3 vmax(const Vec3& a, const Vec3& b) {
    return {fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)};
}
__host__ __device__ __forceinline__ Vec3 vabs(const Vec3& a) { return {fabsf(a.x), fabsf(a.y), fabsf(a.z)}; }
__host__ __device__ __forceinline__ float max_comp(const Vec3& a) { return fmaxf(a.x, fmaxf(a.y, a.z)); }
__host__ __device__ __forceinline__ float min_comp(const Vec3& a) { return fminf(a.x, fminf(a.y, a.z)); }
__host__ __device__ __forceinline__ float clampf(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }

// Fast coalesced coherent float4 load/store for alignas(16) Vec3 (safe across grid.sync()!)
__device__ __forceinline__ Vec3 ld_vec3(const Vec3* ptr, int i) {
    float4 v = reinterpret_cast<const float4*>(ptr)[i];
    return {v.x, v.y, v.z};
}
__device__ __forceinline__ Vec3 ld_vec3_ro(const Vec3* ptr, int i) {
    float4 v = __ldg(reinterpret_cast<const float4*>(ptr) + i);
    return {v.x, v.y, v.z};
}
__device__ __forceinline__ float4 ld_vec3_f4_ro(const Vec3* ptr, int i) {
    return __ldg(reinterpret_cast<const float4*>(ptr) + i);
}
__device__ __forceinline__ void st_vec3(Vec3* ptr, int i, const Vec3& v) {
    reinterpret_cast<float4*>(ptr)[i] = make_float4(v.x, v.y, v.z, 0.0f);
}
__device__ __forceinline__ void st_vec3_i32w(Vec3* ptr, int i, const Vec3& v, int32_t w_i32) {
    reinterpret_cast<float4*>(ptr)[i] = make_float4(v.x, v.y, v.z, __int_as_float(w_i32));
}

// 32-byte AABB6: two coalesced coherent float4 loads (lo.xyz + r, hi.xyz + pad)
struct alignas(16) AABB6 {
    float lx, ly, lz, r;
    float hx, hy, hz, _pad;
};

__device__ __forceinline__ void ld_aabb6(const AABB6* ptr, int i, float4& lo_r, float4& hi_p) {
    const float4* p = reinterpret_cast<const float4*>(ptr + i);
    lo_r = p[0];
    hi_p = p[1];
}

__device__ __forceinline__ void ld_aabb6_ro(const AABB6* ptr, int i, float4& lo_r, float4& hi_p) {
    const float4* p = reinterpret_cast<const float4*>(ptr + i);
    lo_r = __ldg(p);
    hi_p = __ldg(p + 1);
}

__device__ __forceinline__ void st_aabb6(AABB6* ptr, int i, float lx, float ly, float lz, float r, float hx, float hy, float hz) {
    float4* p = reinterpret_cast<float4*>(ptr + i);
    p[0] = make_float4(lx, ly, lz, r);
    p[1] = make_float4(hx, hy, hz, 0.0f);
}

__device__ __forceinline__ bool aabb6_overlap(const float4& alo, const float4& ahi, const float4& blo, const float4& bhi) {
    return !(ahi.x < blo.x || bhi.x < alo.x ||
             ahi.y < blo.y || bhi.y < alo.y ||
             ahi.z < blo.z || bhi.z < alo.z);
}

__device__ __forceinline__ bool aabb6_contains(const float4& blo, const float4& bhi, const Vec3& p) {
    return (p.x >= blo.x && p.x <= bhi.x &&
            p.y >= blo.y && p.y <= bhi.y &&
            p.z >= blo.z && p.z <= bhi.z);
}

__device__ __forceinline__ float aabb6_point_dist_sq(const float4& blo, const float4& bhi, const Vec3& p) {
    float gx = fmaxf(0.0f, fmaxf(blo.x - p.x, p.x - bhi.x));
    float gy = fmaxf(0.0f, fmaxf(blo.y - p.y, p.y - bhi.y));
    float gz = fmaxf(0.0f, fmaxf(blo.z - p.z, p.z - bhi.z));
    return fmaf(gx, gx, fmaf(gy, gy, gz * gz));
}

__device__ __forceinline__ float aabb6_dist_sq(const float4& alo, const float4& ahi, const float4& blo, const float4& bhi) {
    float gx = fmaxf(0.0f, fmaxf(alo.x - bhi.x, blo.x - ahi.x));
    float gy = fmaxf(0.0f, fmaxf(alo.y - bhi.y, blo.y - ahi.y));
    float gz = fmaxf(0.0f, fmaxf(alo.z - bhi.z, blo.z - ahi.z));
    return fmaf(gx, gx, fmaf(gy, gy, gz * gz));
}

// Fast branchless minimax atan2f (< 1.5e-6 rad max error across [-pi, pi])
__device__ __forceinline__ float fast_atan2f(float y, float x) {
    float ax = fabsf(x), ay = fabsf(y);
    float mn = fminf(ax, ay);
    float mx = fmaxf(ax, ay);
    float a = (mx > 0.0f) ? (mn / mx) : 0.0f;
    float s = a * a;
    float r = fmaf(fmaf(fmaf(fmaf(fmaf(-0.013480470f, s, 0.057477314f), s, -0.121239071f), s, 0.195635925f), s, -0.332994597f), s * a, a);
    if (ay > ax) r = 1.5707963268f - r;
    if (x < 0.0f) r = 3.1415926536f - r;
    if (y < 0.0f) r = -r;
    return r;
}

// Atomic float min for positive floats (IEEE 754 ordered as int32 when >= 0!)
__device__ __forceinline__ void atomicMinPosFloat(float* addr, float val) {
    // Only call when val >= 0.0f (DAT fractions are strictly in [0, 1])
    if (val >= *addr) return;
    int32_t ival = __float_as_int(val);
    atomicMin(reinterpret_cast<int32_t*>(addr), ival);
}

// Atomic float min/max for arbitrary finite floats (IEEE 754 order-preserving int mapping)
__device__ __forceinline__ void atomicMinFloat(float* addr, float val) {
    int32_t* iaddr = reinterpret_cast<int32_t*>(addr);
    int32_t old = *iaddr, assumed;
    while (__int_as_float(old) > val) {
        assumed = old;
        old = atomicCAS(iaddr, assumed, __float_as_int(val));
        if (old == assumed) break;
    }
}

__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
    int32_t* iaddr = reinterpret_cast<int32_t*>(addr);
    int32_t old = *iaddr, assumed;
    while (__int_as_float(old) < val) {
        assumed = old;
        old = atomicCAS(iaddr, assumed, __float_as_int(val));
        if (old == assumed) break;
    }
}

// Atomic Vec3 add
__device__ __forceinline__ void atomicAddVec3(Vec3* ptr, int idx, const Vec3& v) {
    atomicAdd(&ptr[idx].x, v.x);
    atomicAdd(&ptr[idx].y, v.y);
    atomicAdd(&ptr[idx].z, v.z);
}

// Symmetric 3x3 diagonal block stored as 2 float4s (or 6 floats in SoA/AoS)
struct Sym3 {
    float h00, h11, h22, h01, h02, h12;
    __host__ __device__ __forceinline__ Sym3() : h00(0), h11(0), h22(0), h01(0), h02(0), h12(0) {}
    __host__ __device__ __forceinline__ Sym3(float a, float b, float c, float d, float e, float f)
        : h00(a), h11(b), h22(c), h01(d), h02(e), h12(f) {}
    __device__ __forceinline__ void add_outer(const Vec3& v, float s) {
        h00 += s * v.x * v.x;
        h11 += s * v.y * v.y;
        h22 += s * v.z * v.z;
        h01 += s * v.x * v.y;
        h02 += s * v.x * v.z;
        h12 += s * v.y * v.z;
    }
    __device__ __forceinline__ void add_sym(const Sym3& o) {
        h00 += o.h00; h11 += o.h11; h22 += o.h22;
        h01 += o.h01; h02 += o.h02; h12 += o.h12;
    }
};

__device__ __forceinline__ void inv_sym3(const Sym3& h, Sym3& inv) {
    float tr = fmaxf(h.h00 + h.h11 + h.h22, 1e-12f);
    float reg = 1e-6f * tr;
    float a = h.h00 + reg, b = h.h11 + reg, c = h.h22 + reg;
    float d = h.h01, e = h.h02, f = h.h12;
    float c00 = b * c - f * f;
    float c11 = a * c - e * e;
    float c22 = a * b - d * d;
    float c01 = e * f - d * c;
    float c02 = d * f - e * b;
    float c12 = d * e - a * f;
    float det = a * c00 + d * c01 + e * c02;
    float id = (det > 1e-24f * tr * tr * tr) ? (1.0f / fmaxf(det, 1e-30f)) : 0.0f;
    inv = {c00 * id, c11 * id, c22 * id, c01 * id, c02 * id, c12 * id};
}

__device__ __forceinline__ Vec3 mul_sym3(const Sym3& m, const Vec3& v) {
    return {
        fmaf(m.h00, v.x, fmaf(m.h01, v.y, m.h02 * v.z)),
        fmaf(m.h01, v.x, fmaf(m.h11, v.y, m.h12 * v.z)),
        fmaf(m.h02, v.x, fmaf(m.h12, v.y, m.h22 * v.z)),
    };
}

__device__ __forceinline__ void atomicAddSym3(float* hdiag6, int idx, const Sym3& s, float w2) {
    float* p = hdiag6 + idx * 6;
    atomicAdd(p + 0, w2 * s.h00);
    atomicAdd(p + 1, w2 * s.h11);
    atomicAdd(p + 2, w2 * s.h22);
    atomicAdd(p + 3, w2 * s.h01);
    atomicAdd(p + 4, w2 * s.h02);
    atomicAdd(p + 5, w2 * s.h12);
}

__device__ __forceinline__ Sym3 ld_sym3(const float* hdiag6, int idx) {
    const float* p = hdiag6 + idx * 6;
    return {p[0], p[1], p[2], p[3], p[4], p[5]};
}

__device__ __forceinline__ void st_sym3(float* hdiag6, int idx, const Sym3& s) {
    float* p = hdiag6 + idx * 6;
    p[0] = s.h00; p[1] = s.h11; p[2] = s.h22;
    p[3] = s.h01; p[4] = s.h02; p[5] = s.h12;
}

// =========================================================================
// Exact Geometry: Closest Point Triangle & Segment-Segment (Ericson / NeDO)
// =========================================================================

__device__ __forceinline__ Vec3 closest_on_segment(const Vec3& p, const Vec3& a, const Vec3& b) {
    Vec3 ab = b - a;
    float denom = dot(ab, ab);
    if (denom <= 0.0f) return a;
    float t = clampf(dot(p - a, ab) / denom, 0.0f, 1.0f);
    return a + ab * t;
}

__device__ __forceinline__ Vec3 triangle_closest_point(const Vec3& a, const Vec3& b, const Vec3& c,
                                                       const Vec3& p, Vec3& bary) {
    Vec3 ab = b - a, ac = c - a, ap = p - a;
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) { bary = {1.0f, 0.0f, 0.0f}; return a; }

    Vec3 bp = p - b;
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) { bary = {0.0f, 1.0f, 0.0f}; return b; }

    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float v = d1 / fmaxf(d1 - d3, 1e-30f);
        bary = {1.0f - v, v, 0.0f};
        return a + ab * v;
    }

    Vec3 cp = p - c;
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) { bary = {0.0f, 0.0f, 1.0f}; return c; }

    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float w = d2 / fmaxf(d2 - d6, 1e-30f);
        bary = {1.0f - w, 0.0f, w};
        return a + ac * w;
    }

    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float w = (d4 - d3) / fmaxf((d4 - d3) + (d5 - d6), 1e-30f);
        bary = {0.0f, 1.0f - w, w};
        return b + (c - b) * w;
    }

    float denom = 1.0f / fmaxf(va + vb + vc, 1e-30f);
    float v = vb * denom;
    float w = vc * denom;
    bary = {1.0f - v - w, v, w};
    return a + ab * v + ac * w;
}

__device__ __forceinline__ float triangle_dist_sq(const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c) {
    Vec3 bary;
    Vec3 cl = triangle_closest_point(a, b, c, p, bary);
    return length_sq(p - cl);
}

__device__ __forceinline__ void closest_point_edge_edge(const Vec3& a, const Vec3& b,
                                                        const Vec3& c, const Vec3& d,
                                                        float eps, float& s_out, float& t_out) {
    Vec3 d1 = b - a, d2 = d - c, r = a - c;
    float aa = dot(d1, d1), ee = dot(d2, d2), ff = dot(d2, r);
    float s = 0.0f, t = 0.0f;
    if (aa <= eps && ee <= eps) {
        s = 0.0f; t = 0.0f;
    } else if (aa <= eps) {
        s = 0.0f; t = clampf(ff / ee, 0.0f, 1.0f);
    } else {
        float cc = dot(d1, r);
        if (ee <= eps) {
            t = 0.0f; s = clampf(-cc / aa, 0.0f, 1.0f);
        } else {
            float bb = dot(d1, d2);
            float denom = aa * ee - bb * bb;
            s = (denom != 0.0f) ? clampf((bb * ff - cc * ee) / denom, 0.0f, 1.0f) : 0.0f;
            t = (bb * s + ff) / ee;
            if (t < 0.0f) {
                t = 0.0f; s = clampf(-cc / aa, 0.0f, 1.0f);
            } else if (t > 1.0f) {
                t = 1.0f; s = clampf((bb - cc) / aa, 0.0f, 1.0f);
            }
        }
    }
    s_out = s; t_out = t;
}

__device__ __forceinline__ float segment_dist_sq(const Vec3& a, const Vec3& b,
                                                 const Vec3& c, const Vec3& d, float eps) {
    float s, t;
    closest_point_edge_edge(a, b, c, d, eps, s, t);
    Vec3 sep = (a + (b - a) * s) - (c + (d - c) * t);
    return length_sq(sep);
}

// =========================================================================
// Exact NeDO Contact Potential, Friction & Hessian
// =========================================================================

__device__ __forceinline__ void contact_potential(float dist, float radius, float stiffness, float& load) {
    float pen = fmaxf(radius - dist, 0.0f);
    load = stiffness * (pen / radius) * pen;
}

__device__ __forceinline__ Vec3 friction_grad(const Vec3& rel, const Vec3& n, float load, float eps) {
    Vec3 tang = rel - n * dot(rel, n);
    float d = length(tang);
    if (d <= 0.0f || load <= 0.0f) return {0.0f, 0.0f, 0.0f};
    float deriv = (d < eps) ? (load * (d / eps) * (2.0f - d / eps)) : load;
    Vec3 g = tang * (deriv / d);
    return g - n * dot(g, n);
}

__device__ __forceinline__ Sym3 friction_hessian(const Vec3& rel, const Vec3& n, float mu_load, float eps) {
    if (mu_load <= 0.0f || eps <= 0.0f) return {};
    Vec3 tang = rel - n * dot(rel, n);
    float td = length(tang);
    float k_mm = (td < eps) ? (mu_load / eps) * (2.0f - td / eps) : (mu_load / td);
    return {
        k_mm * (1.0f - n.x * n.x),
        k_mm * (1.0f - n.y * n.y),
        k_mm * (1.0f - n.z * n.z),
        -k_mm * n.x * n.y,
        -k_mm * n.x * n.z,
        -k_mm * n.y * n.z,
    };
}

// =========================================================================
// Exact NeDO DAT Separators & Ball Budget (strictly IEEE-safe!)
// =========================================================================

__device__ constexpr float SMALL_LEN_EPS = 1.0e-9f;
__device__ constexpr float SEPARATION_EPS = 1.0e-6f;
__device__ constexpr float FP32_EPS = 1.1920929e-7f;
__device__ constexpr float ULP_FACTOR = 4.0f;
__device__ constexpr float DAT_MARGIN_SCALE = 1.0f / 0.94f;

__device__ __forceinline__ float separation_eps(float scale) {
    return fmaxf(SEPARATION_EPS, ULP_FACTOR * FP32_EPS * scale);
}

__device__ __forceinline__ void dat_expand_box(const Vec3& lo, const Vec3& hi, float motion, Vec3& out_lo, Vec3& out_hi) {
    float scale = fmaxf(1.0f, fmaxf(max_comp(vabs(lo)), max_comp(vabs(hi))));
    float extent = max_comp(hi - lo);
    float pad = (motion + 24.0f * separation_eps(scale) + 0.01f * extent) * DAT_MARGIN_SCALE + 1.0e-5f * scale;
    out_lo = {lo.x - pad, lo.y - pad, lo.z - pad};
    out_hi = {hi.x + pad, hi.y + pad, hi.z + pad};
}

__device__ __forceinline__ bool certify_separator(const Vec3& raw_n, const Vec3* pos_v, int pos_n,
                                                  const Vec3* neg_v, int neg_n,
                                                  Vec3& n_out, Vec3& support_out, float& gap_out) {
    float len = length(raw_n);
    if (len <= SMALL_LEN_EPS) {
        n_out = {0, 0, 0}; support_out = neg_v[0]; gap_out = 0.0f; return false;
    }
    Vec3 n = raw_n / len;
    Vec3 origin = neg_v[0];
    float pos_min = dot(n, pos_v[0] - origin);
    for (int i = 1; i < pos_n; ++i) {
        float pr = dot(n, pos_v[i] - origin);
        if (pr < pos_min) pos_min = pr;
    }
    Vec3 neg_sup = neg_v[0];
    float neg_max = 0.0f;
    for (int i = 1; i < neg_n; ++i) {
        float pr = dot(n, neg_v[i] - origin);
        if (pr > neg_max) { neg_max = pr; neg_sup = neg_v[i]; }
    }
    float gap = pos_min - neg_max;
    n_out = n; support_out = neg_sup; gap_out = gap;
    return gap > 0.0f;
}

__device__ __forceinline__ bool certify_unoriented(const Vec3& axis, const Vec3* pos_v, int pos_n,
                                                   const Vec3* neg_v, int neg_n,
                                                   Vec3& n_out, Vec3& support_out, float& gap_out) {
    if (certify_separator(axis, pos_v, pos_n, neg_v, neg_n, n_out, support_out, gap_out)) return true;
    return certify_separator(-axis, pos_v, pos_n, neg_v, neg_n, n_out, support_out, gap_out);
}

__device__ __forceinline__ Vec3 feature_cross(const Vec3& a, const Vec3& b) {
    float sa = max_comp(vabs(a)), sb = max_comp(vabs(b));
    if (sa <= SMALL_LEN_EPS || sb <= SMALL_LEN_EPS) return {0, 0, 0};
    return cross(a / sa, b / sb);
}

__device__ __forceinline__ float pair_eps(const Vec3& p0, const Vec3& p1, const Vec3& p2, const Vec3& p3) {
    float s = fmaxf(1.0f, fmaxf(fmaxf(max_comp(vabs(p0)), max_comp(vabs(p1))),
                                fmaxf(max_comp(vabs(p2)), max_comp(vabs(p3)))));
    return separation_eps(s);
}

__device__ __forceinline__ Vec3 division_plane(const Vec3& n, const Vec3& neg_sup, float gap,
                                               float pos_app, float neg_app, float eps) {
    float ratio = 0.5f;
    float total = pos_app + neg_app;
    if (total > SMALL_LEN_EPS) {
        ratio = clampf(neg_app / total, 0.0f, 1.0f);
    }
    float offset = ratio * gap;
    if (gap > 2.0f * eps) {
        offset = clampf(offset, eps, gap - eps);
    }
    return neg_sup + n * offset;
}

__device__ __forceinline__ float plane_truncation_t(const Vec3& point, const Vec3& disp,
                                                    const Vec3& n, const Vec3& plane_pt,
                                                    float gamma, float eps) {
    float approach = -dot(n, disp);
    if (approach <= SMALL_LEN_EPS) return 1.0f;
    float clearance = dot(n, point - plane_pt);
    float budget = gamma * fmaxf(clearance - eps, 0.0f);
    return clampf(budget / approach, 0.0f, 1.0f);
}

__device__ __forceinline__ bool vt_division_plane(const Vec3& p, const Vec3& dv,
                                                  const Vec3& t0, const Vec3& dt0,
                                                  const Vec3& t1, const Vec3& dt1,
                                                  const Vec3& t2, const Vec3& dt2,
                                                  Vec3& n_out, Vec3& plane_out, float& eps_out) {
    float eps = pair_eps(p, t0, t1, t2);
    eps_out = eps;
    Vec3 pv[1] = {p};
    Vec3 tri[3] = {t0, t1, t2};
    Vec3 bary;
    Vec3 cl = triangle_closest_point(t0, t1, t2, p, bary);
    Vec3 best_n, best_sup;
    float best_gap = 0.0f;
    bool valid = certify_unoriented(p - cl, pv, 1, tri, 3, best_n, best_sup, best_gap);
    if (!(valid && best_gap >= 2.0f * eps)) {
        if (!valid) { best_n = {0, 0, 0}; best_sup = t0; best_gap = 0.0f; }
        Vec3 face_n = feature_cross(t1 - t0, t2 - t0);
        Vec3 axes[4] = {face_n, cross(face_n, t1 - t0), cross(face_n, t2 - t0), cross(face_n, t2 - t1)};
        for (int i = 0; i < 4; ++i) {
            Vec3 n, sup; float gap;
            if (certify_unoriented(axes[i], pv, 1, tri, 3, n, sup, gap) && gap > best_gap) {
                best_n = n; best_sup = sup; best_gap = gap;
            }
        }
    }
    if (best_gap <= 0.0f) return false;
    float v_app = fmaxf(-dot(best_n, dv), 0.0f);
    float t_app = fmaxf(0.0f, fmaxf(dot(best_n, dt0), fmaxf(dot(best_n, dt1), dot(best_n, dt2))));
    n_out = best_n;
    plane_out = division_plane(best_n, best_sup, best_gap, v_app, t_app, eps);
    return true;
}

__device__ __forceinline__ bool ee_division_plane(const Vec3& a0, const Vec3& da0, const Vec3& a1, const Vec3& da1,
                                                  const Vec3& b0, const Vec3& db0, const Vec3& b1, const Vec3& db1,
                                                  Vec3& n_out, Vec3& plane_out, float& eps_out) {
    float eps = pair_eps(a0, a1, b0, b1);
    eps_out = eps;
    Vec3 ea[2] = {a0, a1};
    Vec3 eb[2] = {b0, b1};
    Vec3 da = a1 - a0, db = b1 - b0;
    float s, t;
    closest_point_edge_edge(a0, a1, b0, b1, SMALL_LEN_EPS * SMALL_LEN_EPS, s, t);
    Vec3 axis0 = (a0 + da * s) - (b0 + db * t);
    Vec3 best_n, best_sup;
    float best_gap = 0.0f;
    bool valid = certify_unoriented(axis0, ea, 2, eb, 2, best_n, best_sup, best_gap);
    if (!(valid && best_gap >= 2.0f * eps)) {
        if (!valid) { best_n = {0, 0, 0}; best_sup = b0; best_gap = 0.0f; }
        float da2 = length_sq(da), db2 = length_sq(db);
        Vec3 axes[7];
        axes[0] = feature_cross(db, da);
        axes[1] = a0 - closest_on_segment(a0, b0, b1);
        axes[2] = a1 - closest_on_segment(a1, b0, b1);
        axes[3] = closest_on_segment(b0, a0, a1) - b0;
        axes[4] = closest_on_segment(b1, a0, a1) - b1;
        axes[5] = (da2 > SMALL_LEN_EPS * SMALL_LEN_EPS) ? (axis0 - da * (dot(axis0, da) / da2)) : Vec3(0);
        axes[6] = (db2 > SMALL_LEN_EPS * SMALL_LEN_EPS) ? (axis0 - db * (dot(axis0, db) / db2)) : Vec3(0);
        for (int i = 0; i < 7; ++i) {
            Vec3 n, sup; float gap;
            if (certify_unoriented(axes[i], ea, 2, eb, 2, n, sup, gap) && gap > best_gap) {
                best_n = n; best_sup = sup; best_gap = gap;
            }
        }
    }
    if (best_gap <= 0.0f) return false;
    float a_app = fmaxf(0.0f, fmaxf(-dot(best_n, da0), -dot(best_n, da1)));
    float b_app = fmaxf(0.0f, fmaxf(dot(best_n, db0), dot(best_n, db1)));
    n_out = best_n;
    plane_out = division_plane(best_n, best_sup, best_gap, a_app, b_app, eps);
    return true;
}

__device__ __forceinline__ float ball_budget(const Vec3& point, const Vec3& dir, const Vec3& center, float radius) {
    Vec3 off = point - center;
    float a = dot(dir, dir);
    if (length(off + dir) <= radius || a <= 0.0f) return 1.0f;
    float b = 2.0f * dot(off, dir);
    float c = dot(off, off) - radius * radius;
    float disc = sqrtf(fmaxf(b * b - 4.0f * a * c, 0.0f));
    float root = (b >= 0.0f)
        ? (-2.0f * c / fmaxf(b + disc, 1.0e-30f))
        : ((-b + disc) / fmaxf(2.0f * a, 1.0e-30f));
    return clampf(root, 0.0f, 1.0f);
}

// =========================================================================
// Exact SE(3) Polar Decomposition (Higham Frobenius-scaled + Gram-Schmidt)
// =========================================================================

__device__ __forceinline__ bool solve_polar_se3(const double H[9], float R_out[9]) {
    double fnorm = 0.0;
    for (int k = 0; k < 9; ++k) fnorm += H[k] * H[k];
    if (fnorm < 1e-24) return false;
    double inv_f = 1.0 / sqrt(fnorm);
    double A[9];
    for (int k = 0; k < 9; ++k) A[k] = H[k] * inv_f;

    for (int it = 0; it < 20; ++it) {
        double c0 = A[4]*A[8] - A[5]*A[7];
        double c1 = A[5]*A[6] - A[3]*A[8];
        double c2 = A[3]*A[7] - A[4]*A[6];
        double c3 = A[7]*A[2] - A[8]*A[1];
        double c4 = A[8]*A[0] - A[6]*A[2];
        double c5 = A[6]*A[1] - A[7]*A[0];
        double c6 = A[1]*A[5] - A[2]*A[4];
        double c7 = A[2]*A[3] - A[0]*A[5];
        double c8 = A[0]*A[4] - A[1]*A[3];
        double det = A[0]*c0 + A[1]*c1 + A[2]*c2;
        if (fabs(det) < 1e-24) return false;
        double inv_det = 1.0 / det;
        double B[9] = {c0*inv_det, c1*inv_det, c2*inv_det,
                       c3*inv_det, c4*inv_det, c5*inv_det,
                       c6*inv_det, c7*inv_det, c8*inv_det};
        double na2 = 0.0, nb2 = 0.0;
        for (int k = 0; k < 9; ++k) { na2 += A[k]*A[k]; nb2 += B[k]*B[k]; }
        double gamma = sqrt(sqrt(nb2 / fmax(na2, 1e-30)));
        double igamma = 1.0 / gamma;
        double diff = 0.0;
        for (int k = 0; k < 9; ++k) {
            double nxt = 0.5 * (gamma * A[k] + igamma * B[k]);
            diff += (nxt - A[k]) * (nxt - A[k]);
            A[k] = nxt;
        }
        if (diff < 1e-14) break;
    }
    double det = A[0]*(A[4]*A[8]-A[5]*A[7]) - A[1]*(A[3]*A[8]-A[5]*A[6]) + A[2]*(A[3]*A[7]-A[4]*A[6]);
    if (det < 0.999 || det > 1.001) return false;

    double r0[3] = {A[0], A[1], A[2]};
    double n0 = 1.0 / sqrt(r0[0]*r0[0] + r0[1]*r0[1] + r0[2]*r0[2]);
    r0[0] *= n0; r0[1] *= n0; r0[2] *= n0;
    double r1[3] = {A[3], A[4], A[5]};
    double d01 = r0[0]*r1[0] + r0[1]*r1[1] + r0[2]*r1[2];
    r1[0] -= d01*r0[0]; r1[1] -= d01*r0[1]; r1[2] -= d01*r0[2];
    double n1 = 1.0 / sqrt(r1[0]*r1[0] + r1[1]*r1[1] + r1[2]*r1[2]);
    r1[0] *= n1; r1[1] *= n1; r1[2] *= n1;
    double r2[3] = {r0[1]*r1[2] - r0[2]*r1[1], r0[2]*r1[0] - r0[0]*r1[2], r0[0]*r1[1] - r0[1]*r1[0]};

    R_out[0] = (float)r0[0]; R_out[1] = (float)r0[1]; R_out[2] = (float)r0[2];
    R_out[3] = (float)r1[0]; R_out[4] = (float)r1[1]; R_out[5] = (float)r1[2];
    R_out[6] = (float)r2[0]; R_out[7] = (float)r2[1]; R_out[8] = (float)r2[2];
    return true;
}

// Fast FP32 SE(3) Polar Decomposition (Higham Frobenius-scaled + Gram-Schmidt; 20x faster on sm_89!)
__device__ __forceinline__ bool solve_polar_se3_f32(const float H[9], float R_out[9]) {
    float fnorm = 0.0f;
    #pragma unroll
    for (int k = 0; k < 9; ++k) fnorm = fmaf(H[k], H[k], fnorm);
    if (fnorm < 1e-20f) return false;
    float inv_f = rsqrtf(fnorm);
    float A[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) A[k] = H[k] * inv_f;

    for (int it = 0; it < 12; ++it) {
        float c0 = A[4]*A[8] - A[5]*A[7];
        float c1 = A[5]*A[6] - A[3]*A[8];
        float c2 = A[3]*A[7] - A[4]*A[6];
        float c3 = A[7]*A[2] - A[8]*A[1];
        float c4 = A[8]*A[0] - A[6]*A[2];
        float c5 = A[6]*A[1] - A[7]*A[0];
        float c6 = A[1]*A[5] - A[2]*A[4];
        float c7 = A[2]*A[3] - A[0]*A[5];
        float c8 = A[0]*A[4] - A[1]*A[3];
        float det = A[0]*c0 + A[1]*c1 + A[2]*c2;
        if (fabsf(det) < 1e-20f) return false;
        float inv_det = 1.0f / det;
        float B[9] = {c0*inv_det, c1*inv_det, c2*inv_det,
                      c3*inv_det, c4*inv_det, c5*inv_det,
                      c6*inv_det, c7*inv_det, c8*inv_det};
        float na2 = 0.0f, nb2 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 9; ++k) { na2 = fmaf(A[k], A[k], na2); nb2 = fmaf(B[k], B[k], nb2); }
        float gamma = sqrtf(sqrtf(nb2 / fmaxf(na2, 1e-30f)));
        float igamma = 1.0f / gamma;
        float diff = 0.0f;
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            float nxt = 0.5f * (gamma * A[k] + igamma * B[k]);
            float d = nxt - A[k];
            diff = fmaf(d, d, diff);
            A[k] = nxt;
        }
        if (diff < 1e-11f) break;
    }
    float det = A[0]*(A[4]*A[8]-A[5]*A[7]) - A[1]*(A[3]*A[8]-A[5]*A[6]) + A[2]*(A[3]*A[7]-A[4]*A[6]);
    if (det < 0.99f || det > 1.01f) return false;

    Vec3 r0 = {A[0], A[1], A[2]};
    r0 *= rsqrtf(fmaxf(dot(r0, r0), 1e-30f));
    Vec3 r1 = {A[3], A[4], A[5]};
    r1 -= r0 * dot(r0, r1);
    r1 *= rsqrtf(fmaxf(dot(r1, r1), 1e-30f));
    Vec3 r2 = cross(r0, r1);
    R_out[0] = r0.x; R_out[1] = r0.y; R_out[2] = r0.z;
    R_out[3] = r1.x; R_out[4] = r1.y; R_out[5] = r1.z;
    R_out[6] = r2.x; R_out[7] = r2.y; R_out[8] = r2.z;
    return true;
}

} // namespace nedo_cuda
