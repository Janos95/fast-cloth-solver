// =========================================================================
// Pure-WGSL Port of fast-cloth-solver CUDA Broadphase & DAT Pipeline:
//   1. 16^3 Counting-Sort Spatial Hash (single-dispatch prefix sum, <100 KB!)
//   2. Exact CSR Topological + Rest-Exclusion Filter (binary search)
//   3. GPU SE(3) Rigid-Body Recentering (Higham polar decomposition + Chebyshev)
//   4. Two-Level Narrowband Compaction (outer -> tight grad_vt/ee & dat_vt/ee)
//   5. Exact NeDO-Matching DAT Separating Planes (fused VT+undirected EE)
//
// Strictly <= 7 storage buffers/stage & <= 4 KB workgroup memory (min WebGPU spec).
// =========================================================================

const HASH_DIM: u32 = 16u;
const HASH_MASK: i32 = 15;
const HASH_CELLS: u32 = 4096u;

// bpHash (array<atomic<u32>>, 24578 u32s = 98.3 KB):
const H_F_COUNTS: u32  = 0u;      // 4096
const H_E_COUNTS: u32  = 4096u;   // 4096
const H_F_OFFSETS: u32 = 8192u;   // 4097
const H_E_OFFSETS: u32 = 12289u;  // 4097
const H_F_CURSORS: u32 = 16386u;  // 4096
const H_E_CURSORS: u32 = 20482u;  // 4096

// bpMeta (array<atomic<u32>>, 128 u32s) indices:
const M_OUTER_VT: u32    = 0u;
const M_OUTER_EE: u32    = 1u;
const M_GRAD_VT: u32     = 2u;
const M_GRAD_EE: u32     = 3u;
const M_DAT_VT: u32      = 4u;
const M_DAT_EE: u32      = 5u;
const M_OUTER_VALID: u32 = 6u;
const M_NB_VALID: u32    = 7u;
const M_NEED_OUTER: u32  = 8u;
const M_NEED_NB: u32     = 9u;
const M_NEED_SE3: u32    = 10u;
const M_MAX_EXT_F: u32   = 11u;
const M_MAX_EXT_E: u32   = 12u;
const M_INV_CELL_F: u32  = 13u;
const M_INV_CELL_E: u32  = 14u;
const M_PRED_ACTIVE: u32 = 15u;
const M_HAS_PREV: u32    = 16u;
const M_VT_OVF: u32      = 17u;
const M_EE_OVF: u32      = 18u;
const M_OUTER_REFS: u32  = 19u;
const M_INNER_REFS: u32  = 20u;
// Fused VTEE workgroup split counts:
const M_NB_WG_VT: u32    = 21u;
const M_NB_WG_EE: u32    = 22u;
const M_GRAD_WG_VT: u32  = 23u;
const M_GRAD_WG_EE: u32  = 24u;
const M_DAT_WG_VT: u32   = 25u;
const M_DAT_WG_EE: u32   = 26u;
const M_NB_RAN: u32      = 27u;
const M_OUTER_RAN: u32   = 28u;
// SE(3) accumulators in bpMeta[32..79]:
const M_SE3_MAX_D0: u32     = 32u; // ordered-u32 max(dist^2(pos, oref), dist^2(target, oref))
const M_SE3_MAX_P0_OLD: u32 = 33u; // ordered-u32 max dist^2(pos, old oref)
const M_SE3_MAX_P0: u32     = 34u; // ordered-u32 max dist^2(pos, new oref)
const M_SE3_MAX_B: u32      = 35u; // ordered-u32 max dist^2(both, new oref)
const M_SE3_LO_X: u32       = 36u; // ordered-u32 min x
const M_SE3_LO_Y: u32       = 37u; // ordered-u32 min y
const M_SE3_LO_Z: u32       = 38u; // ordered-u32 min z
const M_SE3_HI_X: u32       = 39u; // ordered-u32 max x
const M_SE3_HI_Y: u32       = 40u; // ordered-u32 max y
const M_SE3_HI_Z: u32       = 41u; // ordered-u32 max z
// SE(3) float matrix R[0..8] at 48..56, means[0..5] at 58..63, H[0..8] at 64..72:
const M_SE3_R: u32       = 48u;
const M_SE3_MEANS: u32   = 58u;
const M_SE3_H: u32       = 64u;

// bpIndirect (array<u32>, 64 u32s = 16 indirect slots of 4 u32s = 256 bytes):
const IND_HASH_PREP: u32  = 0u;   // byte 0   (wgF + wgE + wgV)
const IND_HASH_PRIM: u32  = 4u;   // byte 16  (wgF + wgE)
const IND_PREFIX_2: u32   = 8u;   // byte 32  (2 wgs: faces + edges)
const IND_QUERY_VTEE: u32 = 12u;  // byte 48  (wgSV + wgE)
const IND_HASH_1: u32     = 16u;  // byte 64  (1 wg)
const IND_NB_PREP: u32    = 20u;  // byte 80  (wgV)
const IND_NB_AABBS: u32   = 24u;  // byte 96  (wgF + wgE)
const IND_NB_VTEE: u32    = 28u;  // byte 112 (wgNbVt + wgNbEe)
const IND_NB_1: u32       = 32u;  // byte 128 (1 wg)
const IND_GRAD_VTEE: u32  = 36u;  // byte 144 (wgGradVt + wgGradEe)
const IND_DAT_VTEE: u32   = 40u;  // byte 160 (wgDatVt + wgDatEe)
const IND_SE3_V: u32      = 44u;  // byte 176 (wgV)
const IND_SE3_1: u32      = 48u;  // byte 192 (1 wg)
const IND_PRED_V: u32     = 52u;  // byte 208 (wgV)
const IND_PRED_DAT: u32   = 56u;  // byte 224 (wgDatVt + wgDatEe if predActive)

struct BpUniforms {
    V: u32,
    F: u32,
    E: u32,
    surfV: u32,

    maxOuterVt: u32,
    maxOuterEe: u32,
    maxSubVt: u32,
    maxSubEe: u32,

    queryRadius: f32,
    clothRadius: f32,
    datGamma: f32,
    datRadius: f32,

    edgeEps: f32,
    wgV: u32,
    wgF: u32,
    wgE: u32,

    wgSV: u32,
    wgFE: u32,
    // Offsets into bpFilt (u32 indices):
    offSurfVerts: u32,
    offVtFiltOff: u32,

    offVtFiltTgt: u32,
    offEeFiltOff: u32,
    offEeFiltTgt: u32,
    offFaces: u32,

    offEdges: u32,
    // Offsets into bpPrimScratch (f32 indices):
    offUnsortedE: u32,
    offSortedF: u32,
    offSortedE: u32,

    offNbF: u32,
    offNbE: u32,
    // Offsets into bpPairs (u32 indices, each pair = 2 u32s):
    offOuterEe: u32,
    offGradVt: u32,

    offGradEe: u32,
    offDatVt: u32,
    offDatEe: u32,
    gravDisp: f32,
};

struct SimScalars {
    _reservedPeak: u32,
    gradRms: f32,
    gradNormSq: f32,
    _pad0: u32,
    logScaleX: f32,
    logScaleY: f32,
    logScaleZ: f32,
    _pad1: u32,
    newLogScaleX: f32,
    newLogScaleY: f32,
    newLogScaleZ: f32,
    _pad2: u32,
    vtCount: atomic<u32>,
    eeCount: atomic<u32>,
    refreshFlag: atomic<u32>,
    predictorActive: u32,
    contribCount: atomic<u32>,
    contribOverflow: atomic<u32>,
    _res2: u32,
    _res3: u32,
    invertedTets: atomic<u32>,
    lowestYU32: atomic<u32>,
    maxSpeedSqU32: atomic<u32>,
    detectCount: atomic<u32>,
    vtOverflow: atomic<u32>,
    eeOverflow: atomic<u32>,
    _pad3: u32,
    _pad4: u32,
};

fn f2o(x: f32) -> u32 {
    let b = bitcast<u32>(x);
    let mask = select(0x80000000u, 0xFFFFFFFFu, (b & 0x80000000u) != 0u);
    return b ^ mask;
}

fn o2f(u: u32) -> f32 {
    let mask = select(0xFFFFFFFFu, 0x80000000u, (u & 0x80000000u) != 0u);
    return bitcast<f32>(u ^ mask);
}

fn maxComp3(v: vec3<f32>) -> f32 {
    return max(v.x, max(v.y, v.z));
}

fn ldV3_ro(buf: ptr<storage, array<f32>, read>, idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(buf[o], buf[o + 1u], buf[o + 2u]);
}

fn ldV3_rw(buf: ptr<storage, array<f32>, read_write>, idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(buf[o], buf[o + 1u], buf[o + 2u]);
}

fn stV3(buf: ptr<storage, array<f32>, read_write>, idx: u32, v: vec3<f32>) {
    let o = idx * 3u;
    buf[o] = v.x; buf[o + 1u] = v.y; buf[o + 2u] = v.z;
}

fn aabbPointDistSq(lo: vec3<f32>, hi: vec3<f32>, p: vec3<f32>) -> f32 {
    let d = max(max(lo - p, p - hi), vec3<f32>(0.0));
    return dot(d, d);
}

fn aabbBoxDistSq(alo: vec3<f32>, ahi: vec3<f32>, blo: vec3<f32>, bhi: vec3<f32>) -> f32 {
    let d = max(max(alo - bhi, blo - ahi), vec3<f32>(0.0));
    return dot(d, d);
}

fn triClosest(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, p: vec3<f32>) -> vec3<f32> {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) { return a; }
    let bp = p - b;
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) { return b; }
    let vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) { return c; }
    let vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denom = 1.0 / (va + vb + vc);
    return a + ab * (vb * denom) + ac * (vc * denom);
}

fn triDistSq(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> f32 {
    let cl = triClosest(a, b, c, p);
    let d = p - cl;
    return dot(d, d);
}

fn segClosestST(pa0: vec3<f32>, pa1: vec3<f32>, pb0: vec3<f32>, pb1: vec3<f32>, eps: f32) -> vec2<f32> {
    let d1 = pa1 - pa0;
    let d2 = pb1 - pb0;
    let rv = pa0 - pb0;
    let a = dot(d1, d1);
    let e = dot(d2, d2);
    let f = dot(d2, rv);
    var s = 0.0;
    var t = 0.0;
    if (a <= 1.0e-18 && e <= 1.0e-18) {
        return vec2<f32>(0.0, 0.0);
    } else if (a <= 1.0e-18) {
        t = clamp(f / e, 0.0, 1.0);
    } else {
        let c = dot(d1, rv);
        if (e <= 1.0e-18) {
            s = clamp(-c / a, 0.0, 1.0);
        } else {
            let b = dot(d1, d2);
            let denom = a * e - b * b;
            if (denom > eps * a * e) {
                s = clamp((b * f - c * e) / denom, 0.0, 1.0);
            } else {
                s = 0.5;
            }
            t = (b * s + f) / e;
            if (t < 0.0) { t = 0.0; s = clamp(-c / a, 0.0, 1.0); }
            else if (t > 1.0) { t = 1.0; s = clamp((b - c) / a, 0.0, 1.0); }
        }
    }
    return vec2<f32>(s, t);
}

fn segDistSq(pa0: vec3<f32>, pa1: vec3<f32>, pb0: vec3<f32>, pb1: vec3<f32>, eps: f32) -> f32 {
    let st = segClosestST(pa0, pa1, pb0, pb1, eps);
    let sep = (pa0 + (pa1 - pa0) * st.x) - (pb0 + (pb1 - pb0) * st.y);
    return dot(sep, sep);
}

fn csrContains(filt: ptr<storage, array<u32>, read>, offBase: u32, tgtBase: u32, row: u32, key: u32) -> bool {
    var lo = filt[offBase + row];
    var hi = filt[offBase + row + 1u];
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        let v = filt[tgtBase + mid];
        if (v == key) { return true; }
        if (v < key) { lo = mid + 1u; }
        else { hi = mid; }
    }
    return false;
}

fn setIndirectSlot(ind: ptr<storage, array<u32>, read_write>, slot: u32, x: u32) {
    ind[slot + 0u] = x;
    ind[slot + 1u] = 1u;
    ind[slot + 2u] = 1u;
    ind[slot + 3u] = 0u;
}

fn hashCellKey(p: vec3<f32>, invCell: f32) -> u32 {
    let kx = u32(i32(floor(p.x * invCell)) & HASH_MASK);
    let ky = u32(i32(floor(p.y * invCell)) & HASH_MASK);
    let kz = u32(i32(floor(p.z * invCell)) & HASH_MASK);
    return kx | (ky << 4u) | (kz << 8u);
}

// =========================================================================
// 1. Step Start Check + Incremental SE(3) Recentering + StepAux Pack (7 storage bufs)
// =========================================================================

@group(0) @binding(0) var<uniform> s_u: BpUniforms;
@group(0) @binding(1) var<storage, read> s_pos: array<f32>;
@group(0) @binding(2) var<storage, read> s_target: array<f32>;
@group(0) @binding(3) var<storage, read> s_bodyContact: array<f32>;
@group(0) @binding(4) var<storage, read_write> s_cand: array<f32>;
@group(0) @binding(5) var<storage, read_write> s_ref: array<f32>;
@group(0) @binding(6) var<storage, read_write> s_meta: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> s_stepAux: array<f32>;

var<workgroup> se3_smem0: array<vec4<f32>, 64>;
var<workgroup> se3_smem1: array<vec4<f32>, 64>;
var<workgroup> se3_smem2: array<vec4<f32>, 64>;

fn se3_meta_add_f32(idx: u32, delta: f32) {
    if (delta == 0.0) { return; }
    var oldBits = atomicLoad(&s_meta[idx]);
    loop {
        let newVal = bitcast<f32>(oldBits) + delta;
        let res = atomicCompareExchangeWeak(&s_meta[idx], oldBits, bitcast<u32>(newVal));
        if (res.exchanged) { break; }
        oldBits = res.old_value;
    }
}

fn clampedSe3Half(a: vec3<f32>, b: vec3<f32>, datRadius: f32) -> vec3<f32> {
    let half = 0.5 * (b - a);
    let maxSh = 0.85 * datRadius;
    let h2 = dot(half, half);
    if (h2 > maxSh * maxSh) {
        return half * (maxSh * inverseSqrt(h2));
    }
    return half;
}

@compute @workgroup_size(64)
fn bp_step_prep_reset(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i == 0u) {
        atomicStore(&s_meta[M_NEED_OUTER], 0u);
        atomicStore(&s_meta[M_NEED_NB], 0u);
        atomicStore(&s_meta[M_NEED_SE3], 0u);
        atomicStore(&s_meta[M_PRED_ACTIVE], 1u);
        atomicStore(&s_meta[M_SE3_MAX_D0], f2o(0.0));
        atomicStore(&s_meta[M_SE3_MAX_P0_OLD], f2o(0.0));
        atomicStore(&s_meta[M_SE3_MAX_P0], f2o(0.0));
        atomicStore(&s_meta[M_SE3_MAX_B], f2o(0.0));
        atomicStore(&s_meta[M_SE3_LO_X], f2o(1.0e30));
        atomicStore(&s_meta[M_SE3_LO_Y], f2o(1.0e30));
        atomicStore(&s_meta[M_SE3_LO_Z], f2o(1.0e30));
        atomicStore(&s_meta[M_SE3_HI_X], f2o(-1.0e30));
        atomicStore(&s_meta[M_SE3_HI_Y], f2o(-1.0e30));
        atomicStore(&s_meta[M_SE3_HI_Z], f2o(-1.0e30));
    }
    if (i < 15u) {
        atomicStore(&s_meta[M_SE3_MEANS + i], bitcast<u32>(0.0f));
    }
}

// Copies pos -> cand, packs [cur, inertial, bodyContact] into stepAux for fused gather+VE,
// and computes max dist^2 to outerRef + incremental SE(3) means in ONE pass!
@compute @workgroup_size(64)
fn bp_se3_means_check(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let lid = lid_v.x;
    let i = gid.x;
    let V = s_u.V;
    let valid = i < V;
    let outerValid = atomicLoad(&s_meta[M_OUTER_VALID]) != 0u;

    var dm = 0.0;
    var dp = 0.0;
    var rb = vec3<f32>(0.0);
    var mid = vec3<f32>(0.0);
    if (valid) {
        let a = ldV3_ro(&s_pos, i);
        let inrt = ldV3_ro(&s_target, i);
        let b = inrt - vec3<f32>(0.0, s_u.gravDisp, 0.0);
        stV3(&s_cand, i, a);

        // Pack stepAux dynamic slices: [restMassH(5V), cur(3V), inertial(3V), bodyContact(6V)]
        let curOff = 5u * V + i * 3u;
        s_stepAux[curOff + 0u] = a.x; s_stepAux[curOff + 1u] = a.y; s_stepAux[curOff + 2u] = a.z;
        let inrtOff = 8u * V + i * 3u;
        s_stepAux[inrtOff + 0u] = inrt.x; s_stepAux[inrtOff + 1u] = inrt.y; s_stepAux[inrtOff + 2u] = inrt.z;
        let bcSrc = i * 6u;
        let bcDst = 11u * V + i * 6u;
        s_stepAux[bcDst + 0u] = s_bodyContact[bcSrc + 0u];
        s_stepAux[bcDst + 1u] = s_bodyContact[bcSrc + 1u];
        s_stepAux[bcDst + 2u] = s_bodyContact[bcSrc + 2u];
        s_stepAux[bcDst + 3u] = s_bodyContact[bcSrc + 3u];
        s_stepAux[bcDst + 4u] = s_bodyContact[bcSrc + 4u];
        s_stepAux[bcDst + 5u] = s_bodyContact[bcSrc + 5u];

        if (outerValid) {
            let oref = ldV3_rw(&s_ref, i);
            let ch = clampedSe3Half(a, b, s_u.datRadius);
            let bClamped = a + 2.0 * ch;
            let da = a - oref;
            let db = bClamped - oref;
            dp = dot(da, da);
            dm = max(dp, dot(db, db));
            rb = ldV3_rw(&s_ref, V + i);
            mid = a + ch;
        }
    }

    se3_smem0[lid] = vec4<f32>(rb, dm);
    se3_smem1[lid] = vec4<f32>(mid, dp);
    workgroupBarrier();
    for (var k = 32u; k > 0u; k >>= 1u) {
        if (lid < k) {
            let a0 = se3_smem0[lid];
            let b0 = se3_smem0[lid + k];
            let a1 = se3_smem1[lid];
            let b1 = se3_smem1[lid + k];
            se3_smem0[lid] = vec4<f32>(a0.xyz + b0.xyz, max(a0.w, b0.w));
            se3_smem1[lid] = vec4<f32>(a1.xyz + b1.xyz, max(a1.w, b1.w));
        }
        workgroupBarrier();
    }
    if (lid == 0u && outerValid) {
        let m = se3_smem0[0].w;
        let p = se3_smem1[0].w;
        if (m > 0.0) { atomicMax(&s_meta[M_SE3_MAX_D0], f2o(m)); }
        if (p > 0.0) { atomicMax(&s_meta[M_SE3_MAX_P0_OLD], f2o(p)); }
        se3_meta_add_f32(M_SE3_MEANS + 0u, se3_smem0[0].x);
        se3_meta_add_f32(M_SE3_MEANS + 1u, se3_smem0[0].y);
        se3_meta_add_f32(M_SE3_MEANS + 2u, se3_smem0[0].z);
        se3_meta_add_f32(M_SE3_MEANS + 3u, se3_smem1[0].x);
        se3_meta_add_f32(M_SE3_MEANS + 4u, se3_smem1[0].y);
        se3_meta_add_f32(M_SE3_MEANS + 5u, se3_smem1[0].z);
    }
}

@compute @workgroup_size(64)
fn bp_se3_cov(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let lid = lid_v.x;
    let i = gid.x;
    let V = s_u.V;
    let invN = 1.0 / f32(V);
    let mr = vec3<f32>(
        bitcast<f32>(atomicLoad(&s_meta[M_SE3_MEANS + 0u])) * invN,
        bitcast<f32>(atomicLoad(&s_meta[M_SE3_MEANS + 1u])) * invN,
        bitcast<f32>(atomicLoad(&s_meta[M_SE3_MEANS + 2u])) * invN,
    );
    let mc = vec3<f32>(
        bitcast<f32>(atomicLoad(&s_meta[M_SE3_MEANS + 3u])) * invN,
        bitcast<f32>(atomicLoad(&s_meta[M_SE3_MEANS + 4u])) * invN,
        bitcast<f32>(atomicLoad(&s_meta[M_SE3_MEANS + 5u])) * invN,
    );
    var r0 = vec3<f32>(0.0);
    var r1 = vec3<f32>(0.0);
    var r2 = vec3<f32>(0.0);
    if (i < V) {
        let a = ldV3_ro(&s_pos, i);
        let b = ldV3_ro(&s_target, i) - vec3<f32>(0.0, s_u.gravDisp, 0.0);
        let rb = ldV3_rw(&s_ref, V + i);
        let d = (a + clampedSe3Half(a, b, s_u.datRadius)) - mc;
        let p = rb - mr;
        r0 = d.x * p;
        r1 = d.y * p;
        r2 = d.z * p;
    }
    se3_smem0[lid] = vec4<f32>(r0, 0.0);
    se3_smem1[lid] = vec4<f32>(r1, 0.0);
    se3_smem2[lid] = vec4<f32>(r2, 0.0);
    workgroupBarrier();
    for (var k = 32u; k > 0u; k >>= 1u) {
        if (lid < k) {
            se3_smem0[lid] += se3_smem0[lid + k];
            se3_smem1[lid] += se3_smem1[lid + k];
            se3_smem2[lid] += se3_smem2[lid + k];
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        se3_meta_add_f32(M_SE3_H + 0u, se3_smem0[0].x);
        se3_meta_add_f32(M_SE3_H + 1u, se3_smem0[0].y);
        se3_meta_add_f32(M_SE3_H + 2u, se3_smem0[0].z);
        se3_meta_add_f32(M_SE3_H + 3u, se3_smem1[0].x);
        se3_meta_add_f32(M_SE3_H + 4u, se3_smem1[0].y);
        se3_meta_add_f32(M_SE3_H + 5u, se3_smem1[0].z);
        se3_meta_add_f32(M_SE3_H + 6u, se3_smem2[0].x);
        se3_meta_add_f32(M_SE3_H + 7u, se3_smem2[0].y);
        se3_meta_add_f32(M_SE3_H + 8u, se3_smem2[0].z);
    }
}

@compute @workgroup_size(1)
fn bp_se3_polar() {
    var A: array<f32, 9>;
    var fnorm = 0.0;
    for (var k = 0u; k < 9u; k = k + 1u) {
        let v = bitcast<f32>(atomicLoad(&s_meta[M_SE3_H + k]));
        A[k] = v;
        fnorm += v * v;
    }
    var ok = fnorm >= 1.0e-20;
    if (ok) {
        let invF = inverseSqrt(fnorm);
        for (var k = 0u; k < 9u; k = k + 1u) { A[k] *= invF; }
        for (var it = 0u; it < 12u; it = it + 1u) {
            let c0 = A[4]*A[8] - A[5]*A[7];
            let c1 = A[5]*A[6] - A[3]*A[8];
            let c2 = A[3]*A[7] - A[4]*A[6];
            let c3 = A[7]*A[2] - A[8]*A[1];
            let c4 = A[8]*A[0] - A[6]*A[2];
            let c5 = A[6]*A[1] - A[7]*A[0];
            let c6 = A[1]*A[5] - A[2]*A[4];
            let c7 = A[2]*A[3] - A[0]*A[5];
            let c8 = A[0]*A[4] - A[1]*A[3];
            let det = A[0]*c0 + A[1]*c1 + A[2]*c2;
            if (abs(det) < 1.0e-20) { ok = false; break; }
            let invD = 1.0 / det;
            var B = array<f32, 9>(c0*invD, c1*invD, c2*invD, c3*invD, c4*invD, c5*invD, c6*invD, c7*invD, c8*invD);
            var na2 = 0.0; var nb2 = 0.0;
            for (var k = 0u; k < 9u; k = k + 1u) { na2 += A[k]*A[k]; nb2 += B[k]*B[k]; }
            let gamma = sqrt(sqrt(nb2 / max(na2, 1.0e-30)));
            let igamma = 1.0 / gamma;
            var diff = 0.0;
            for (var k = 0u; k < 9u; k = k + 1u) {
                let nxt = 0.5 * (gamma * A[k] + igamma * B[k]);
                let d = nxt - A[k];
                diff += d * d;
                A[k] = nxt;
            }
            if (diff < 1.0e-11) { break; }
        }
        let det = A[0]*(A[4]*A[8]-A[5]*A[7]) - A[1]*(A[3]*A[8]-A[5]*A[6]) + A[2]*(A[3]*A[7]-A[4]*A[6]);
        if (det < 0.99 || det > 1.01) { ok = false; }
    }
    if (ok) {
        var r0 = vec3<f32>(A[0], A[1], A[2]);
        r0 *= inverseSqrt(max(dot(r0, r0), 1.0e-30));
        var r1 = vec3<f32>(A[3], A[4], A[5]);
        r1 -= r0 * dot(r0, r1);
        r1 *= inverseSqrt(max(dot(r1, r1), 1.0e-30));
        let r2 = cross(r0, r1);
        atomicStore(&s_meta[M_SE3_R + 0u], bitcast<u32>(r0.x));
        atomicStore(&s_meta[M_SE3_R + 1u], bitcast<u32>(r0.y));
        atomicStore(&s_meta[M_SE3_R + 2u], bitcast<u32>(r0.z));
        atomicStore(&s_meta[M_SE3_R + 3u], bitcast<u32>(r1.x));
        atomicStore(&s_meta[M_SE3_R + 4u], bitcast<u32>(r1.y));
        atomicStore(&s_meta[M_SE3_R + 5u], bitcast<u32>(r1.z));
        atomicStore(&s_meta[M_SE3_R + 6u], bitcast<u32>(r2.x));
        atomicStore(&s_meta[M_SE3_R + 7u], bitcast<u32>(r2.y));
        atomicStore(&s_meta[M_SE3_R + 8u], bitcast<u32>(r2.z));
    } else {
        atomicStore(&s_meta[M_SE3_R + 0u], bitcast<u32>(1.0f));
        atomicStore(&s_meta[M_SE3_R + 1u], bitcast<u32>(0.0f));
        atomicStore(&s_meta[M_SE3_R + 2u], bitcast<u32>(0.0f));
        atomicStore(&s_meta[M_SE3_R + 3u], bitcast<u32>(0.0f));
        atomicStore(&s_meta[M_SE3_R + 4u], bitcast<u32>(1.0f));
        atomicStore(&s_meta[M_SE3_R + 5u], bitcast<u32>(0.0f));
        atomicStore(&s_meta[M_SE3_R + 6u], bitcast<u32>(0.0f));
        atomicStore(&s_meta[M_SE3_R + 7u], bitcast<u32>(0.0f));
        atomicStore(&s_meta[M_SE3_R + 8u], bitcast<u32>(1.0f));
    }
}

fn ldSe3R(i: u32) -> f32 { return bitcast<f32>(atomicLoad(&s_meta[M_SE3_R + i])); }

@compute @workgroup_size(64)
fn bp_se3_bounds(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let lid = lid_v.x;
    let i = gid.x;
    let V = s_u.V;
    let r0 = vec3<f32>(ldSe3R(0u), ldSe3R(1u), ldSe3R(2u));
    let r1 = vec3<f32>(ldSe3R(3u), ldSe3R(4u), ldSe3R(5u));
    let r2 = vec3<f32>(ldSe3R(6u), ldSe3R(7u), ldSe3R(8u));
    var lo = vec3<f32>(1.0e30);
    var hi = vec3<f32>(-1.0e30);
    if (i < V) {
        let rb = ldV3_rw(&s_ref, V + i);
        let rot = vec3<f32>(dot(r0, rb), dot(r1, rb), dot(r2, rb));
        let a = ldV3_ro(&s_pos, i);
        let b = ldV3_ro(&s_target, i) - vec3<f32>(0.0, s_u.gravDisp, 0.0);
        let bClamped = a + 2.0 * clampedSe3Half(a, b, s_u.datRadius);
        let d0 = a - rot;
        let d1 = bClamped - rot;
        lo = min(d0, d1);
        hi = max(d0, d1);
    }
    se3_smem0[lid] = vec4<f32>(lo, 0.0);
    se3_smem1[lid] = vec4<f32>(hi, 0.0);
    workgroupBarrier();
    for (var k = 32u; k > 0u; k >>= 1u) {
        if (lid < k) {
            se3_smem0[lid] = min(se3_smem0[lid], se3_smem0[lid + k]);
            se3_smem1[lid] = max(se3_smem1[lid], se3_smem1[lid + k]);
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        atomicMin(&s_meta[M_SE3_LO_X], f2o(se3_smem0[0].x));
        atomicMin(&s_meta[M_SE3_LO_Y], f2o(se3_smem0[0].y));
        atomicMin(&s_meta[M_SE3_LO_Z], f2o(se3_smem0[0].z));
        atomicMax(&s_meta[M_SE3_HI_X], f2o(se3_smem1[0].x));
        atomicMax(&s_meta[M_SE3_HI_Y], f2o(se3_smem1[0].y));
        atomicMax(&s_meta[M_SE3_HI_Z], f2o(se3_smem1[0].z));
    }
}

@compute @workgroup_size(64)
fn bp_se3_verify(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let lid = lid_v.x;
    let i = gid.x;
    let V = s_u.V;
    let r0 = vec3<f32>(ldSe3R(0u), ldSe3R(1u), ldSe3R(2u));
    let r1 = vec3<f32>(ldSe3R(3u), ldSe3R(4u), ldSe3R(5u));
    let r2 = vec3<f32>(ldSe3R(6u), ldSe3R(7u), ldSe3R(8u));
    let tc = 0.5 * vec3<f32>(
        o2f(atomicLoad(&s_meta[M_SE3_LO_X])) + o2f(atomicLoad(&s_meta[M_SE3_HI_X])),
        o2f(atomicLoad(&s_meta[M_SE3_LO_Y])) + o2f(atomicLoad(&s_meta[M_SE3_HI_Y])),
        o2f(atomicLoad(&s_meta[M_SE3_LO_Z])) + o2f(atomicLoad(&s_meta[M_SE3_HI_Z])),
    );
    var lp0 = 0.0;
    var lboth = 0.0;
    if (i < V) {
        let rb = ldV3_rw(&s_ref, V + i);
        let nr = vec3<f32>(dot(r0, rb), dot(r1, rb), dot(r2, rb)) + tc;
        let a = ldV3_ro(&s_pos, i);
        let b = ldV3_ro(&s_target, i) - vec3<f32>(0.0, s_u.gravDisp, 0.0);
        let bClamped = a + 2.0 * clampedSe3Half(a, b, s_u.datRadius);
        let d0v = a - nr;
        let d1v = bClamped - nr;
        lp0 = dot(d0v, d0v);
        lboth = max(lp0, dot(d1v, d1v));
    }
    se3_smem0[lid] = vec4<f32>(lp0, lboth, 0.0, 0.0);
    workgroupBarrier();
    for (var k = 32u; k > 0u; k >>= 1u) {
        if (lid < k) {
            se3_smem0[lid] = max(se3_smem0[lid], se3_smem0[lid + k]);
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        if (se3_smem0[0].x > 0.0) { atomicMax(&s_meta[M_SE3_MAX_P0], f2o(se3_smem0[0].x)); }
        if (se3_smem0[0].y > 0.0) { atomicMax(&s_meta[M_SE3_MAX_B], f2o(se3_smem0[0].y)); }
    }
}

@compute @workgroup_size(64)
fn bp_se3_commit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let V = s_u.V;
    let maxP0 = o2f(atomicLoad(&s_meta[M_SE3_MAX_P0]));
    let maxB  = o2f(atomicLoad(&s_meta[M_SE3_MAX_B]));
    let oldD0 = o2f(atomicLoad(&s_meta[M_SE3_MAX_D0]));
    let capR  = s_u.datRadius * 0.99;
    let accept = (maxP0 < capR * capR) && (maxB < oldD0);
    if (!accept) {
        if (i == 0u) {
            let oldP0 = o2f(atomicLoad(&s_meta[M_SE3_MAX_P0_OLD]));
            if (oldP0 >= capR * capR) {
                atomicStore(&s_meta[M_NEED_OUTER], 1u);
            }
        }
        return;
    }
    if (i >= V) { return; }

    let r0 = vec3<f32>(ldSe3R(0u), ldSe3R(1u), ldSe3R(2u));
    let r1 = vec3<f32>(ldSe3R(3u), ldSe3R(4u), ldSe3R(5u));
    let r2 = vec3<f32>(ldSe3R(6u), ldSe3R(7u), ldSe3R(8u));
    let tc = 0.5 * vec3<f32>(
        o2f(atomicLoad(&s_meta[M_SE3_LO_X])) + o2f(atomicLoad(&s_meta[M_SE3_HI_X])),
        o2f(atomicLoad(&s_meta[M_SE3_LO_Y])) + o2f(atomicLoad(&s_meta[M_SE3_HI_Y])),
        o2f(atomicLoad(&s_meta[M_SE3_LO_Z])) + o2f(atomicLoad(&s_meta[M_SE3_HI_Z])),
    );
    let rb = ldV3_rw(&s_ref, V + i);
    let nr = vec3<f32>(dot(r0, rb), dot(r1, rb), dot(r2, rb)) + tc;
    stV3(&s_ref, i, nr);
}

// Indirect setup kernels (2 storage buffers: si_meta, si_ind -> zero indirect aliasing!)
@group(0) @binding(0) var<uniform> si_u: BpUniforms;
@group(0) @binding(1) var<storage, read_write> si_meta: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> si_ind: array<u32>;

@compute @workgroup_size(1)
fn bp_se3_decide() {
    let outerValid = atomicLoad(&si_meta[M_OUTER_VALID]) != 0u;
    let d0 = o2f(atomicLoad(&si_meta[M_SE3_MAX_D0]));
    let safeR = si_u.datRadius * 0.78;
    let doSe3 = outerValid && (d0 >= safeR * safeR);
    if (!outerValid) {
        atomicStore(&si_meta[M_NEED_OUTER], 1u);
    }
    atomicStore(&si_meta[M_NEED_SE3], select(0u, 1u, doSe3));
    setIndirectSlot(&si_ind, IND_SE3_V, select(0u, si_u.wgV, doSe3));
    setIndirectSlot(&si_ind, IND_SE3_1, select(0u, 1u, doSe3));
}

@compute @workgroup_size(1)
fn bp_set_outer_indirect() {
    let need = (atomicLoad(&si_meta[M_NEED_OUTER]) != 0u) || (atomicLoad(&si_meta[M_OUTER_VALID]) == 0u);
    atomicStore(&si_meta[M_OUTER_RAN], select(0u, 1u, need));
    if (need) {
        atomicStore(&si_meta[M_MAX_EXT_F], f2o(0.0));
        atomicStore(&si_meta[M_MAX_EXT_E], f2o(0.0));
        atomicStore(&si_meta[M_OUTER_VT], 0u);
        atomicStore(&si_meta[M_OUTER_EE], 0u);
        atomicAdd(&si_meta[M_OUTER_REFS], 1u);
    }
    let wgSVq = (si_u.surfV + 1u) >> 1u;
    let wgEq  = (si_u.E + 1u) >> 1u;
    setIndirectSlot(&si_ind, IND_HASH_PREP,  select(0u, si_u.wgFE + si_u.wgV, need));
    setIndirectSlot(&si_ind, IND_HASH_PRIM,  select(0u, si_u.wgFE, need));
    setIndirectSlot(&si_ind, IND_PREFIX_2,   select(0u, 2u, need));
    setIndirectSlot(&si_ind, IND_QUERY_VTEE, select(0u, wgSVq + wgEq, need));
    setIndirectSlot(&si_ind, IND_HASH_1,     select(0u, 1u, need));
}

// =========================================================================
// 2. 16^3 Counting-Sort Spatial Hash (Faces + Undirected Edges, 6 storage bufs)
// =========================================================================

@group(0) @binding(0) var<uniform> h_u: BpUniforms;
@group(0) @binding(1) var<storage, read> h_x: array<f32>;
@group(0) @binding(2) var<storage, read> h_filt: array<u32>;
@group(0) @binding(3) var<storage, read_write> h_prim: array<f32>;
@group(0) @binding(4) var<storage, read_write> h_hash: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> h_ref: array<f32>;
@group(0) @binding(6) var<storage, read_write> h_meta: array<atomic<u32>>;

var<workgroup> h_maxSmem: array<f32, 64>;
var<workgroup> h_scanSmem: array<u32, 256>;

// Pass 1: Fused outerRef copy + unsorted face & edge centers/AABBs + max extent (1 dispatch!)
@compute @workgroup_size(64)
fn bp_hash_prep(
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let lid = lid_v.x;
    let wgF = h_u.wgF;
    let wgFE = h_u.wgFE;
    var ext = 0.0;

    if (wgid.x < wgF) {
        let f = wgid.x * 64u + lid;
        if (f < h_u.F) {
            let fo = h_u.offFaces + f * 3u;
            let a = ldV3_ro(&h_x, h_filt[fo]);
            let b = ldV3_ro(&h_x, h_filt[fo + 1u]);
            let c = ldV3_ro(&h_x, h_filt[fo + 2u]);
            let lo = min(a, min(b, c));
            let hi = max(a, max(b, c));
            let ctr = 0.5 * (lo + hi);
            let o = f * 10u;
            h_prim[o + 0u] = ctr.x; h_prim[o + 1u] = ctr.y; h_prim[o + 2u] = ctr.z;
            h_prim[o + 3u] = lo.x;  h_prim[o + 4u] = lo.y;  h_prim[o + 5u] = lo.z;
            h_prim[o + 6u] = hi.x;  h_prim[o + 7u] = hi.y;  h_prim[o + 8u] = hi.z;
            ext = maxComp3(hi - lo);
        }
    } else if (wgid.x < wgFE) {
        let e = (wgid.x - wgF) * 64u + lid;
        if (e < h_u.E) {
            let eo = h_u.offEdges + e * 2u;
            let a = ldV3_ro(&h_x, h_filt[eo]);
            let b = ldV3_ro(&h_x, h_filt[eo + 1u]);
            let lo = min(a, b);
            let hi = max(a, b);
            let ctr = 0.5 * (lo + hi);
            let o = h_u.offUnsortedE + e * 10u;
            h_prim[o + 0u] = ctr.x; h_prim[o + 1u] = ctr.y; h_prim[o + 2u] = ctr.z;
            h_prim[o + 3u] = lo.x;  h_prim[o + 4u] = lo.y;  h_prim[o + 5u] = lo.z;
            h_prim[o + 6u] = hi.x;  h_prim[o + 7u] = hi.y;  h_prim[o + 8u] = hi.z;
            ext = maxComp3(hi - lo);
        }
    } else {
        let v = (wgid.x - wgFE) * 64u + lid;
        let V = h_u.V;
        if (v < V) {
            let x = ldV3_ro(&h_x, v);
            stV3(&h_ref, v, x);
            stV3(&h_ref, V + v, x);
        }
    }

    h_maxSmem[lid] = ext;
    workgroupBarrier();
    for (var k = 32u; k > 0u; k >>= 1u) {
        if (lid < k) { h_maxSmem[lid] = max(h_maxSmem[lid], h_maxSmem[lid + k]); }
        workgroupBarrier();
    }
    if (lid == 0u && h_maxSmem[0] > 0.0 && wgid.x < wgFE) {
        let slot = select(M_MAX_EXT_E, M_MAX_EXT_F, wgid.x < wgF);
        atomicMax(&h_meta[slot], f2o(h_maxSmem[0]));
    }
}

// Pass 2: Compute 16^3 hash keys & increment histograms (faces + edges in 1 dispatch!)
@compute @workgroup_size(64)
fn bp_hash_keys_hist(
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let lid = lid_v.x;
    let wgF = h_u.wgF;
    if (wgid.x < wgF) {
        let f = wgid.x * 64u + lid;
        let ext = o2f(atomicLoad(&h_meta[M_MAX_EXT_F]));
        let invCell = 1.0 / ((h_u.queryRadius + 0.5 * ext) * 1.001 + 1.0e-6);
        if (f == 0u) { atomicStore(&h_meta[M_INV_CELL_F], bitcast<u32>(invCell)); }
        if (f >= h_u.F) { return; }
        let o = f * 10u;
        let ctr = vec3<f32>(h_prim[o], h_prim[o + 1u], h_prim[o + 2u]);
        let key = hashCellKey(ctr, invCell);
        h_prim[o + 9u] = bitcast<f32>(key);
        atomicAdd(&h_hash[H_F_COUNTS + key], 1u);
    } else {
        let e = (wgid.x - wgF) * 64u + lid;
        let ext = o2f(atomicLoad(&h_meta[M_MAX_EXT_E]));
        let invCell = 1.0 / ((h_u.queryRadius + ext) * 1.001 + 1.0e-6);
        if (e == 0u) { atomicStore(&h_meta[M_INV_CELL_E], bitcast<u32>(invCell)); }
        if (e >= h_u.E) { return; }
        let o = h_u.offUnsortedE + e * 10u;
        let ctr = vec3<f32>(h_prim[o], h_prim[o + 1u], h_prim[o + 2u]);
        let key = hashCellKey(ctr, invCell);
        h_prim[o + 9u] = bitcast<f32>(key);
        atomicAdd(&h_hash[H_E_COUNTS + key], 1u);
    }
}

// Pass 3: SINGLE-DISPATCH 16^3 prefix sum (2 workgroups x 256 threads: wg 0 = faces, wg 1 = edges!)
// Each thread scans 16 cells, does 256-wide scan in 1 KB smem, writes offsets+cursors, zeroes counts!
@compute @workgroup_size(256)
fn bp_hash_prefix_fused(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let lid = lid_v.x;
    let isEdge = wgid.x >= 1u;
    let cntBase = select(H_F_COUNTS, H_E_COUNTS, isEdge);
    let offBase = select(H_F_OFFSETS, H_E_OFFSETS, isEdge);
    let curBase = select(H_F_CURSORS, H_E_CURSORS, isEdge);

    let base = lid * 16u;
    var loc: array<u32, 16>;
    var sum = 0u;
    for (var k = 0u; k < 16u; k = k + 1u) {
        let c = atomicLoad(&h_hash[cntBase + base + k]);
        loc[k] = c;
        sum += c;
    }

    h_scanSmem[lid] = sum;
    workgroupBarrier();
    for (var off = 1u; off < 256u; off <<= 1u) {
        let v = select(0u, h_scanSmem[lid - off], lid >= off);
        workgroupBarrier();
        h_scanSmem[lid] += v;
        workgroupBarrier();
    }

    var run = h_scanSmem[lid] - sum;
    for (var k = 0u; k < 16u; k = k + 1u) {
        let idx = base + k;
        atomicStore(&h_hash[offBase + idx], run);
        atomicStore(&h_hash[curBase + idx], run);
        atomicStore(&h_hash[cntBase + idx], 0u);
        run += loc[k];
    }
    if (lid == 255u) {
        atomicStore(&h_hash[offBase + HASH_CELLS], run);
    }
}

// Pass 4: Scatter sorted faces & edges into packed contiguous structs (1 dispatch!)
@compute @workgroup_size(64)
fn bp_hash_scatter(
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let lid = lid_v.x;
    let wgF = h_u.wgF;
    if (wgid.x < wgF) {
        let f = wgid.x * 64u + lid;
        if (f >= h_u.F) { return; }
        let uo = f * 10u;
        let key = bitcast<u32>(h_prim[uo + 9u]);
        let dst = atomicAdd(&h_hash[H_F_CURSORS + key], 1u);
        let fo = h_u.offFaces + f * 3u;
        let v0 = h_filt[fo]; let v1 = h_filt[fo + 1u]; let v2 = h_filt[fo + 2u];
        let p0 = ldV3_ro(&h_x, v0); let p1 = ldV3_ro(&h_x, v1); let p2 = ldV3_ro(&h_x, v2);
        let so = h_u.offSortedF + dst * 20u;
        h_prim[so + 0u]  = p0.x; h_prim[so + 1u]  = p0.y; h_prim[so + 2u]  = p0.z;
        h_prim[so + 3u]  = p1.x; h_prim[so + 4u]  = p1.y; h_prim[so + 5u]  = p1.z;
        h_prim[so + 6u]  = p2.x; h_prim[so + 7u]  = p2.y; h_prim[so + 8u]  = p2.z;
        h_prim[so + 9u]  = h_prim[uo + 3u]; h_prim[so + 10u] = h_prim[uo + 4u]; h_prim[so + 11u] = h_prim[uo + 5u];
        h_prim[so + 12u] = h_prim[uo + 6u]; h_prim[so + 13u] = h_prim[uo + 7u]; h_prim[so + 14u] = h_prim[uo + 8u];
        h_prim[so + 15u] = bitcast<f32>(v0);
        h_prim[so + 16u] = bitcast<f32>(v1);
        h_prim[so + 17u] = bitcast<f32>(v2);
        h_prim[so + 18u] = bitcast<f32>(f);
        h_prim[so + 19u] = 0.0;
    } else {
        let e = (wgid.x - wgF) * 64u + lid;
        if (e >= h_u.E) { return; }
        let uo = h_u.offUnsortedE + e * 10u;
        let key = bitcast<u32>(h_prim[uo + 9u]);
        let dst = atomicAdd(&h_hash[H_E_CURSORS + key], 1u);
        let eo = h_u.offEdges + e * 2u;
        let v0 = h_filt[eo]; let v1 = h_filt[eo + 1u];
        let p0 = ldV3_ro(&h_x, v0); let p1 = ldV3_ro(&h_x, v1);
        let so = h_u.offSortedE + dst * 16u;
        h_prim[so + 0u]  = p0.x; h_prim[so + 1u]  = p0.y; h_prim[so + 2u]  = p0.z;
        h_prim[so + 3u]  = p1.x; h_prim[so + 4u]  = p1.y; h_prim[so + 5u]  = p1.z;
        h_prim[so + 6u]  = h_prim[uo + 3u]; h_prim[so + 7u]  = h_prim[uo + 4u]; h_prim[so + 8u]  = h_prim[uo + 5u];
        h_prim[so + 9u]  = h_prim[uo + 6u]; h_prim[so + 10u] = h_prim[uo + 7u]; h_prim[so + 11u] = h_prim[uo + 8u];
        h_prim[so + 12u] = bitcast<f32>(v0);
        h_prim[so + 13u] = bitcast<f32>(v1);
        h_prim[so + 14u] = bitcast<f32>(e);
        h_prim[so + 15u] = bitcast<f32>(key);
    }
}

// =========================================================================
// 3. Fused Spatial Hash Query (VT + Undirected EE in ONE dispatch! 6 storage bufs)
// =========================================================================

@group(0) @binding(0) var<uniform> q_u: BpUniforms;
@group(0) @binding(1) var<storage, read> q_x: array<f32>;
@group(0) @binding(2) var<storage, read> q_filt: array<u32>;
@group(0) @binding(3) var<storage, read> q_prim: array<f32>;
@group(0) @binding(4) var<storage, read> q_hash: array<u32>;
@group(0) @binding(5) var<storage, read_write> q_pairs: array<u32>;
@group(0) @binding(6) var<storage, read_write> q_meta: array<atomic<u32>>;

// 1 warp (32 lanes) per query primitive (2 queries per 64-thread workgroup):
// 100% coalesced sorted-bucket reads & zero warp divergence (matches CUDA!)
@compute @workgroup_size(64)
fn bp_hash_query_vtee(
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let lid = lid_v.x;
    let lane = lid & 31u;
    let sub = lid >> 5u;
    let wgSVq = (q_u.surfV + 1u) >> 1u;
    let r = q_u.queryRadius;
    let r2 = r * r;
    let r2a = (r + 1.0e-5) * (r + 1.0e-5);

    if (wgid.x < wgSVq) {
        let idx = wgid.x * 2u + sub;
        if (idx >= q_u.surfV) { return; }
        let v = q_filt[q_u.offSurfVerts + idx];
        let pv = ldV3_ro(&q_x, v);
        let invCell = bitcast<f32>(atomicLoad(&q_meta[M_INV_CELL_F]));
        let cx = i32(floor(pv.x * invCell)) & HASH_MASK;
        let cy = i32(floor(pv.y * invCell)) & HASH_MASK;
        let cz = i32(floor(pv.z * invCell)) & HASH_MASK;
        let sx = (cx - 1) & HASH_MASK;
        let nspan = select(2, 1, sx <= 13);
        let sxHi0 = min(sx + 3, 16);
        let sxHi1 = sx + 3 - 16;
        let cap = q_u.maxOuterVt;

        for (var dz = -1; dz <= 1; dz = dz + 1) {
            let zbase = u32((cz + dz) & HASH_MASK) << 8u;
            for (var dy = -1; dy <= 1; dy = dy + 1) {
                let base = zbase | (u32((cy + dy) & HASH_MASK) << 4u);
                for (var sp = 0; sp < nspan; sp = sp + 1) {
                    let loIdx = select(base, base + u32(sx), sp == 0);
                    let hiIdx = select(base + u32(sxHi1), base + u32(sxHi0), sp == 0);
                    let lo = q_hash[H_F_OFFSETS + loIdx];
                    let hi = q_hash[H_F_OFFSETS + hiIdx];
                    for (var row = lo + lane; row < hi; row = row + 32u) {
                        let so = q_u.offSortedF + row * 20u;
                        let flo = vec3<f32>(q_prim[so + 9u],  q_prim[so + 10u], q_prim[so + 11u]);
                        let fhi = vec3<f32>(q_prim[so + 12u], q_prim[so + 13u], q_prim[so + 14u]);
                        if (aabbPointDistSq(flo, fhi, pv) >= r2a) { continue; }
                        let fv0 = bitcast<u32>(q_prim[so + 15u]);
                        let fv1 = bitcast<u32>(q_prim[so + 16u]);
                        let fv2 = bitcast<u32>(q_prim[so + 17u]);
                        if (v == fv0 || v == fv1 || v == fv2) { continue; }
                        let fid = bitcast<u32>(q_prim[so + 18u]);
                        if (csrContains(&q_filt, q_u.offVtFiltOff, q_u.offVtFiltTgt, v, fid)) { continue; }
                        let a = vec3<f32>(q_prim[so + 0u], q_prim[so + 1u], q_prim[so + 2u]);
                        let b = vec3<f32>(q_prim[so + 3u], q_prim[so + 4u], q_prim[so + 5u]);
                        let c = vec3<f32>(q_prim[so + 6u], q_prim[so + 7u], q_prim[so + 8u]);
                        if (triDistSq(pv, a, b, c) < r2) {
                            let dst = atomicAdd(&q_meta[M_OUTER_VT], 1u);
                            if (dst < cap) {
                                q_pairs[dst * 2u] = v;
                                q_pairs[dst * 2u + 1u] = fid;
                            }
                        }
                    }
                }
            }
        }
    } else {
        let row = (wgid.x - wgSVq) * 2u + sub;
        if (row >= q_u.E) { return; }
        let soA = q_u.offSortedE + row * 16u;
        let pa0 = vec3<f32>(q_prim[soA + 0u], q_prim[soA + 1u], q_prim[soA + 2u]);
        let pa1 = vec3<f32>(q_prim[soA + 3u], q_prim[soA + 4u], q_prim[soA + 5u]);
        let alo = vec3<f32>(q_prim[soA + 6u], q_prim[soA + 7u], q_prim[soA + 8u]);
        let ahi = vec3<f32>(q_prim[soA + 9u], q_prim[soA + 10u], q_prim[soA + 11u]);
        let a0 = bitcast<u32>(q_prim[soA + 12u]);
        let a1 = bitcast<u32>(q_prim[soA + 13u]);
        let src = bitcast<u32>(q_prim[soA + 14u]);
        let key = bitcast<u32>(q_prim[soA + 15u]);

        let cx = i32(key & 15u);
        let cy = i32((key >> 4u) & 15u);
        let cz = i32((key >> 8u) & 15u);
        let sx = (cx - 1) & HASH_MASK;
        let nspan = select(2, 1, sx <= 13);
        let sxHi0 = min(sx + 3, 16);
        let sxHi1 = sx + 3 - 16;
        let cap = q_u.maxOuterEe;
        let eeBase = q_u.offOuterEe;

        for (var dz = -1; dz <= 1; dz = dz + 1) {
            let zbase = u32((cz + dz) & HASH_MASK) << 8u;
            for (var dy = -1; dy <= 1; dy = dy + 1) {
                let base = zbase | (u32((cy + dy) & HASH_MASK) << 4u);
                for (var sp = 0; sp < nspan; sp = sp + 1) {
                    let loIdx = select(base, base + u32(sx), sp == 0);
                    let hiIdx = select(base + u32(sxHi1), base + u32(sxHi0), sp == 0);
                    var lo = q_hash[H_E_OFFSETS + loIdx];
                    let hi = q_hash[H_E_OFFSETS + hiIdx];
                    // Undirected pairs: strictly rowB > row (HALF as many pairs as directed!)
                    if (hi <= row + 1u) { continue; }
                    if (lo <= row) { lo = row + 1u; }
                    for (var rowB = lo + lane; rowB < hi; rowB = rowB + 32u) {
                        let soB = q_u.offSortedE + rowB * 16u;
                        let blo = vec3<f32>(q_prim[soB + 6u], q_prim[soB + 7u], q_prim[soB + 8u]);
                        let bhi = vec3<f32>(q_prim[soB + 9u], q_prim[soB + 10u], q_prim[soB + 11u]);
                        if (aabbBoxDistSq(alo, ahi, blo, bhi) >= r2a) { continue; }
                        let b0 = bitcast<u32>(q_prim[soB + 12u]);
                        let b1 = bitcast<u32>(q_prim[soB + 13u]);
                        if (a0 == b0 || a0 == b1 || a1 == b0 || a1 == b1) { continue; }
                        let eb = bitcast<u32>(q_prim[soB + 14u]);
                        let eaMin = min(src, eb);
                        let ebMax = max(src, eb);
                        if (csrContains(&q_filt, q_u.offEeFiltOff, q_u.offEeFiltTgt, eaMin, ebMax)) { continue; }
                        let pb0 = vec3<f32>(q_prim[soB + 0u], q_prim[soB + 1u], q_prim[soB + 2u]);
                        let pb1 = vec3<f32>(q_prim[soB + 3u], q_prim[soB + 4u], q_prim[soB + 5u]);
                        if (segDistSq(pa0, pa1, pb0, pb1, q_u.edgeEps) < r2) {
                            let dst = atomicAdd(&q_meta[M_OUTER_EE], 1u);
                            if (dst < cap) {
                                q_pairs[eeBase + dst * 2u] = eaMin;
                                q_pairs[eeBase + dst * 2u + 1u] = ebMax;
                            }
                        }
                    }
                }
            }
        }
    }
}

// =========================================================================
// 4. Outer Finalize + Two-Level Narrowband Compaction (<= 7 storage buffers)
// =========================================================================

@group(0) @binding(0) var<uniform> nb_u: BpUniforms;
@group(0) @binding(1) var<storage, read> nb_pos: array<f32>;
@group(0) @binding(2) var<storage, read> nb_cand: array<f32>;
@group(0) @binding(3) var<storage, read> nb_filt: array<u32>;
@group(0) @binding(4) var<storage, read_write> nb_ref: array<f32>;
@group(0) @binding(5) var<storage, read_write> nb_prim: array<f32>;
@group(0) @binding(6) var<storage, read_write> nb_meta: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> nb_ind: array<u32>;

// Fused outer hash finalize + narrowband indirect setup (saves 1 dispatch per refresh!)
@compute @workgroup_size(1)
fn bp_hash_fin_and_set_nb() {
    if (atomicLoad(&nb_meta[M_OUTER_RAN]) != 0u) {
        var ovt = atomicLoad(&nb_meta[M_OUTER_VT]);
        if (ovt > nb_u.maxOuterVt) {
            ovt = nb_u.maxOuterVt;
            atomicStore(&nb_meta[M_OUTER_VT], ovt);
            atomicStore(&nb_meta[M_VT_OVF], 1u);
        }
        var oee = atomicLoad(&nb_meta[M_OUTER_EE]);
        if (oee > nb_u.maxOuterEe) {
            oee = nb_u.maxOuterEe;
            atomicStore(&nb_meta[M_OUTER_EE], oee);
            atomicStore(&nb_meta[M_EE_OVF], 1u);
        }
        atomicStore(&nb_meta[M_OUTER_VALID], 1u);
        atomicStore(&nb_meta[M_NEED_OUTER], 0u);
        atomicStore(&nb_meta[M_NEED_NB], 1u);
        atomicStore(&nb_meta[M_OUTER_RAN], 0u);
    }

    let need = (atomicLoad(&nb_meta[M_NEED_NB]) != 0u) || (atomicLoad(&nb_meta[M_NB_VALID]) == 0u);
    if (need) {
        atomicStore(&nb_meta[M_GRAD_VT], 0u);
        atomicStore(&nb_meta[M_GRAD_EE], 0u);
        atomicStore(&nb_meta[M_DAT_VT], 0u);
        atomicStore(&nb_meta[M_DAT_EE], 0u);
    }
    let ovt = atomicLoad(&nb_meta[M_OUTER_VT]);
    let oee = atomicLoad(&nb_meta[M_OUTER_EE]);
    let wgVt = select(0u, min((ovt + 127u) / 128u, 2048u), need && ovt > 0u);
    let wgEe = select(0u, min((oee + 127u) / 128u, 2048u), need && oee > 0u);
    atomicStore(&nb_meta[M_NB_WG_VT], wgVt);
    atomicStore(&nb_meta[M_NB_WG_EE], wgEe);
    atomicStore(&nb_meta[M_NB_RAN], select(0u, 1u, need));

    setIndirectSlot(&nb_ind, IND_NB_PREP,  select(0u, nb_u.wgV, need));
    setIndirectSlot(&nb_ind, IND_NB_AABBS, select(0u, nb_u.wgFE, need));
    setIndirectSlot(&nb_ind, IND_NB_VTEE,  wgVt + wgEe);
    setIndirectSlot(&nb_ind, IND_NB_1,     select(0u, 1u, need));
}

// Build per-vertex subRef + adaptive r_v[i] (1.5mm floor prevents single-vertex L-BFGS clipping spikes!)
@compute @workgroup_size(64)
fn bp_nb_prep_build(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let V = nb_u.V;
    if (i >= V) { return; }
    let rBase = V * 12u; // 4 * 3V floats
    let cp = ldV3_ro(&nb_cand, i);
    let pp = ldV3_ro(&nb_pos, i);
    let minR = min(0.0015, nb_u.datRadius);
    let usePrev = atomicLoad(&nb_meta[M_HAS_PREV]) != 0u;
    let predMove = length(cp - pp);
    let optMove = select(0.0, length(pp - ldV3_rw(&nb_ref, 3u * V + i)), usePrev);
    let dispR = max(2.2 * optMove + 0.0005, 1.5 * predMove + 0.0005);
    stV3(&nb_ref, 2u * V + i, cp); // subRef
    stV3(&nb_ref, 3u * V + i, cp); // prevPostPred
    nb_ref[rBase + i] = clamp(dispR, minR, nb_u.datRadius);
}

// Expand per-vertex subRef + r_v[i] (used on inner refresh during iterations)
@compute @workgroup_size(64)
fn bp_nb_prep_expand(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let V = nb_u.V;
    if (i == 0u) {
        atomicAdd(&nb_meta[M_INNER_REFS], 1u);
    }
    if (i >= V) { return; }
    let rBase = V * 12u;
    let cp = ldV3_ro(&nb_cand, i);
    let moved = length(cp - ldV3_rw(&nb_ref, 2u * V + i));
    var r = nb_ref[rBase + i];
    if (moved >= r * 0.70) {
        r = min(nb_u.datRadius, max(r * 3.0, moved * 2.2 + 0.0010));
    }
    stV3(&nb_ref, 2u * V + i, cp);
    nb_ref[rBase + i] = r;
}

// Build face & edge narrowband AABBs + radii in ONE dispatch!
@compute @workgroup_size(64)
fn bp_nb_build_aabbs(
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let lid = lid_v.x;
    let V = nb_u.V;
    let rBase = V * 12u;
    let wgF = nb_u.wgF;
    if (wgid.x < wgF) {
        let f = wgid.x * 64u + lid;
        if (f >= nb_u.F) { return; }
        let fo = nb_u.offFaces + f * 3u;
        let a = nb_filt[fo]; let b = nb_filt[fo + 1u]; let c = nb_filt[fo + 2u];
        let pa = ldV3_rw(&nb_ref, 2u * V + a);
        let pb = ldV3_rw(&nb_ref, 2u * V + b);
        let pc = ldV3_rw(&nb_ref, 2u * V + c);
        let lo = min(pa, min(pb, pc));
        let hi = max(pa, max(pb, pc));
        let fr = max(nb_ref[rBase + a], max(nb_ref[rBase + b], nb_ref[rBase + c]));
        let o = nb_u.offNbF + f * 8u;
        nb_prim[o + 0u] = lo.x; nb_prim[o + 1u] = lo.y; nb_prim[o + 2u] = lo.z; nb_prim[o + 3u] = fr;
        nb_prim[o + 4u] = hi.x; nb_prim[o + 5u] = hi.y; nb_prim[o + 6u] = hi.z; nb_prim[o + 7u] = 0.0;
    } else {
        let e = (wgid.x - wgF) * 64u + lid;
        if (e >= nb_u.E) { return; }
        let eo = nb_u.offEdges + e * 2u;
        let a = nb_filt[eo]; let b = nb_filt[eo + 1u];
        let pa = ldV3_rw(&nb_ref, 2u * V + a);
        let pb = ldV3_rw(&nb_ref, 2u * V + b);
        let lo = min(pa, pb);
        let hi = max(pa, pb);
        let er = max(nb_ref[rBase + a], nb_ref[rBase + b]);
        let o = nb_u.offNbE + e * 8u;
        nb_prim[o + 0u] = lo.x; nb_prim[o + 1u] = lo.y; nb_prim[o + 2u] = lo.z; nb_prim[o + 3u] = er;
        nb_prim[o + 4u] = hi.x; nb_prim[o + 5u] = hi.y; nb_prim[o + 6u] = hi.z; nb_prim[o + 7u] = 0.0;
    }
}

// Fused narrowband compaction (VT + EE in ONE dispatch! 5 storage buffers!)
@group(0) @binding(0) var<uniform> cp_u: BpUniforms;
@group(0) @binding(1) var<storage, read> cp_filt: array<u32>;
@group(0) @binding(2) var<storage, read> cp_ref: array<f32>;
@group(0) @binding(3) var<storage, read> cp_prim: array<f32>;
@group(0) @binding(4) var<storage, read_write> cp_pairs: array<u32>;
@group(0) @binding(5) var<storage, read_write> cp_meta: array<atomic<u32>>;

@compute @workgroup_size(128)
fn bp_nb_compact_vtee(
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let lid = lid_v.x;
    let wgVt = atomicLoad(&cp_meta[M_NB_WG_VT]);
    let V = cp_u.V;

    if (wgid.x < wgVt) {
        let nOvt = atomicLoad(&cp_meta[M_OUTER_VT]);
        let stride = wgVt * 128u;
        let rBase = V * 12u;
        var k = wgid.x * 128u + lid;
        while (k < nOvt) {
            let v = cp_pairs[k * 2u];
            let f = cp_pairs[k * 2u + 1u];
            let pv = ldV3_ro(&cp_ref, 2u * V + v);
            let o = cp_u.offNbF + f * 8u;
            let flo = vec3<f32>(cp_prim[o + 0u], cp_prim[o + 1u], cp_prim[o + 2u]);
            let fr  = cp_prim[o + 3u];
            let fhi = vec3<f32>(cp_prim[o + 4u], cp_prim[o + 5u], cp_prim[o + 6u]);
            let mDat = cp_ref[rBase + v] + fr + 1.0e-4;
            let mGrad = mDat + cp_u.clothRadius;
            if (aabbPointDistSq(flo, fhi, pv) <= mGrad * mGrad) {
                let fo = cp_u.offFaces + f * 3u;
                let a = ldV3_ro(&cp_ref, 2u * V + cp_filt[fo]);
                let b = ldV3_ro(&cp_ref, 2u * V + cp_filt[fo + 1u]);
                let c = ldV3_ro(&cp_ref, 2u * V + cp_filt[fo + 2u]);
                let d2 = triDistSq(pv, a, b, c);
                if (d2 <= mGrad * mGrad) {
                    let dst = atomicAdd(&cp_meta[M_GRAD_VT], 1u);
                    if (dst < cp_u.maxSubVt) {
                        cp_pairs[cp_u.offGradVt + dst * 2u] = v;
                        cp_pairs[cp_u.offGradVt + dst * 2u + 1u] = f;
                    }
                    if (d2 <= mDat * mDat) {
                        let dd = atomicAdd(&cp_meta[M_DAT_VT], 1u);
                        if (dd < cp_u.maxSubVt) {
                            cp_pairs[cp_u.offDatVt + dd * 2u] = v;
                            cp_pairs[cp_u.offDatVt + dd * 2u + 1u] = f;
                        }
                    }
                }
            }
            k += stride;
        }
    } else {
        let wgEe = atomicLoad(&cp_meta[M_NB_WG_EE]);
        let nOee = atomicLoad(&cp_meta[M_OUTER_EE]);
        let stride = wgEe * 128u;
        let eeBase = cp_u.offOuterEe;
        var k = (wgid.x - wgVt) * 128u + lid;
        while (k < nOee) {
            let ea = cp_pairs[eeBase + k * 2u];
            let eb = cp_pairs[eeBase + k * 2u + 1u];
            let oa = cp_u.offNbE + ea * 8u;
            let ob = cp_u.offNbE + eb * 8u;
            let alo = vec3<f32>(cp_prim[oa + 0u], cp_prim[oa + 1u], cp_prim[oa + 2u]);
            let ar  = cp_prim[oa + 3u];
            let ahi = vec3<f32>(cp_prim[oa + 4u], cp_prim[oa + 5u], cp_prim[oa + 6u]);
            let blo = vec3<f32>(cp_prim[ob + 0u], cp_prim[ob + 1u], cp_prim[ob + 2u]);
            let br  = cp_prim[ob + 3u];
            let bhi = vec3<f32>(cp_prim[ob + 4u], cp_prim[ob + 5u], cp_prim[ob + 6u]);
            let mDat = ar + br + 1.0e-4;
            let mGrad = mDat + cp_u.clothRadius;
            if (aabbBoxDistSq(alo, ahi, blo, bhi) <= mGrad * mGrad) {
                let eao = cp_u.offEdges + ea * 2u;
                let ebo = cp_u.offEdges + eb * 2u;
                let a0 = ldV3_ro(&cp_ref, 2u * V + cp_filt[eao]);
                let a1 = ldV3_ro(&cp_ref, 2u * V + cp_filt[eao + 1u]);
                let b0 = ldV3_ro(&cp_ref, 2u * V + cp_filt[ebo]);
                let b1 = ldV3_ro(&cp_ref, 2u * V + cp_filt[ebo + 1u]);
                let d2 = segDistSq(a0, a1, b0, b1, cp_u.edgeEps);
                if (d2 <= mGrad * mGrad) {
                    let dst = atomicAdd(&cp_meta[M_GRAD_EE], 1u);
                    if (dst < cp_u.maxSubEe) {
                        cp_pairs[cp_u.offGradEe + dst * 2u] = ea;
                        cp_pairs[cp_u.offGradEe + dst * 2u + 1u] = eb;
                    }
                    if (d2 <= mDat * mDat) {
                        let dd = atomicAdd(&cp_meta[M_DAT_EE], 1u);
                        if (dd < cp_u.maxSubEe) {
                            cp_pairs[cp_u.offDatEe + dd * 2u] = ea;
                            cp_pairs[cp_u.offDatEe + dd * 2u + 1u] = eb;
                        }
                    }
                }
            }
            k += stride;
        }
    }
}

@group(0) @binding(0) var<uniform> fn_u: BpUniforms;
@group(0) @binding(1) var<storage, read_write> fn_meta: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> fn_ind: array<u32>;
@group(0) @binding(3) var<storage, read_write> fn_scalars: SimScalars;

@compute @workgroup_size(1)
fn bp_nb_finalize() {
    atomicStore(&fn_scalars.detectCount, atomicLoad(&fn_meta[M_OUTER_REFS]));
    if (atomicLoad(&fn_meta[M_NB_RAN]) == 0u) {
        let predAct0 = atomicLoad(&fn_meta[M_PRED_ACTIVE]) != 0u;
        let wgDat = atomicLoad(&fn_meta[M_DAT_WG_VT]) + atomicLoad(&fn_meta[M_DAT_WG_EE]);
        setIndirectSlot(&fn_ind, IND_PRED_V,   select(0u, fn_u.wgV, predAct0));
        setIndirectSlot(&fn_ind, IND_PRED_DAT, select(0u, wgDat, predAct0));
        return;
    }
    var gvt = atomicLoad(&fn_meta[M_GRAD_VT]);
    var gee = atomicLoad(&fn_meta[M_GRAD_EE]);
    var dvt = atomicLoad(&fn_meta[M_DAT_VT]);
    var dee = atomicLoad(&fn_meta[M_DAT_EE]);
    if (gvt > fn_u.maxSubVt) { gvt = fn_u.maxSubVt; atomicStore(&fn_meta[M_VT_OVF], 1u); }
    if (gee > fn_u.maxSubEe) { gee = fn_u.maxSubEe; atomicStore(&fn_meta[M_EE_OVF], 1u); }
    if (dvt > fn_u.maxSubVt) { dvt = fn_u.maxSubVt; atomicStore(&fn_meta[M_VT_OVF], 1u); }
    if (dee > fn_u.maxSubEe) { dee = fn_u.maxSubEe; atomicStore(&fn_meta[M_EE_OVF], 1u); }

    atomicStore(&fn_meta[M_GRAD_VT], gvt);
    atomicStore(&fn_meta[M_GRAD_EE], gee);
    atomicStore(&fn_meta[M_DAT_VT],  dvt);
    atomicStore(&fn_meta[M_DAT_EE],  dee);
    atomicStore(&fn_meta[M_NB_VALID], 1u);
    atomicStore(&fn_meta[M_NEED_NB], 0u);
    atomicStore(&fn_meta[M_HAS_PREV], 1u);

    let wgGradVt = select(0u, min((gvt + 127u) / 128u, 2048u), gvt > 0u);
    let wgGradEe = select(0u, min((gee + 127u) / 128u, 2048u), gee > 0u);
    let wgDatVt  = select(0u, min((dvt + 127u) / 128u, 2048u), dvt > 0u);
    let wgDatEe  = select(0u, min((dee + 127u) / 128u, 2048u), dee > 0u);

    atomicStore(&fn_meta[M_GRAD_WG_VT], wgGradVt);
    atomicStore(&fn_meta[M_GRAD_WG_EE], wgGradEe);
    atomicStore(&fn_meta[M_DAT_WG_VT],  wgDatVt);
    atomicStore(&fn_meta[M_DAT_WG_EE],  wgDatEe);

    setIndirectSlot(&fn_ind, IND_GRAD_VTEE, wgGradVt + wgGradEe);
    setIndirectSlot(&fn_ind, IND_DAT_VTEE,  wgDatVt + wgDatEe);

    let predAct = atomicLoad(&fn_meta[M_PRED_ACTIVE]) != 0u;
    setIndirectSlot(&fn_ind, IND_PRED_V,   select(0u, fn_u.wgV, predAct));
    setIndirectSlot(&fn_ind, IND_PRED_DAT, select(0u, wgDatVt + wgDatEe, predAct));

    // Mirror active narrowband counts + overflow into NeDO's scalarsBuf for HUD diagnostics!
    atomicStore(&fn_scalars.vtCount, gvt);
    atomicStore(&fn_scalars.eeCount, gee);
    atomicStore(&fn_scalars.detectCount, atomicLoad(&fn_meta[M_OUTER_REFS]));
    if (atomicLoad(&fn_meta[M_VT_OVF]) != 0u) { atomicStore(&fn_scalars.vtOverflow, 1u); }
    if (atomicLoad(&fn_meta[M_EE_OVF]) != 0u) { atomicStore(&fn_scalars.eeOverflow, 1u); }
}

// =========================================================================
// 5. Fused Exact NeDO-Matching DAT Separating Planes (VT + Undirected EE!)
// =========================================================================

const SMALL_LEN_EPS: f32 = 1.0e-9;
const SEPARATION_EPS: f32 = 1.0e-6;

struct SepResult {
    ok: bool,
    n: vec3<f32>,
    sup: vec3<f32>,
    gap: f32,
};

fn sepEps(scale: f32) -> f32 {
    return max(SEPARATION_EPS, 4.76837158e-7 * scale);
}

fn pairEps4(p0: vec3<f32>, p1: vec3<f32>, p2: vec3<f32>, p3: vec3<f32>) -> f32 {
    let s = max(1.0, max(max(maxComp3(abs(p0)), maxComp3(abs(p1))), max(maxComp3(abs(p2)), maxComp3(abs(p3)))));
    return sepEps(s);
}

fn featureCross(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    let sa = maxComp3(abs(a));
    let sb = maxComp3(abs(b));
    if (sa <= SMALL_LEN_EPS || sb <= SMALL_LEN_EPS) { return vec3<f32>(0.0); }
    return cross(a / sa, b / sb);
}

fn certifyVT(rawN: vec3<f32>, p: vec3<f32>, t0: vec3<f32>, t1: vec3<f32>, t2: vec3<f32>) -> SepResult {
    let len = length(rawN);
    if (len <= SMALL_LEN_EPS) { return SepResult(false, vec3<f32>(0.0), t0, 0.0); }
    var n = rawN / len;
    for (var sign = 0; sign < 2; sign = sign + 1) {
        let posMin = dot(n, p - t0);
        var negMax = 0.0;
        var negSup = t0;
        let pr1 = dot(n, t1 - t0);
        if (pr1 > negMax) { negMax = pr1; negSup = t1; }
        let pr2 = dot(n, t2 - t0);
        if (pr2 > negMax) { negMax = pr2; negSup = t2; }
        let gap = posMin - negMax;
        if (gap > 0.0) { return SepResult(true, n, negSup, gap); }
        n = -n;
    }
    return SepResult(false, vec3<f32>(0.0), t0, 0.0);
}

fn certifyEE(rawN: vec3<f32>, a0: vec3<f32>, a1: vec3<f32>, b0: vec3<f32>, b1: vec3<f32>) -> SepResult {
    let len = length(rawN);
    if (len <= SMALL_LEN_EPS) { return SepResult(false, vec3<f32>(0.0), b0, 0.0); }
    var n = rawN / len;
    for (var sign = 0; sign < 2; sign = sign + 1) {
        let posMin = min(dot(n, a0 - b0), dot(n, a1 - b0));
        let pr1 = dot(n, b1 - b0);
        let negMax = max(0.0, pr1);
        let negSup = select(b0, b1, pr1 > 0.0);
        let gap = posMin - negMax;
        if (gap > 0.0) { return SepResult(true, n, negSup, gap); }
        n = -n;
    }
    return SepResult(false, vec3<f32>(0.0), b0, 0.0);
}

fn divisionPlane(n: vec3<f32>, negSup: vec3<f32>, gap: f32, posApp: f32, negApp: f32, eps: f32) -> vec3<f32> {
    var ratio = 0.5;
    if (gap >= 2.0 * eps) {
        let total = posApp + negApp;
        if (total > 0.0) { ratio = negApp / total; }
        let lo = max(0.05, eps / gap);
        ratio = clamp(ratio, lo, 1.0 - lo);
    }
    return negSup + n * (ratio * gap);
}

fn planeTruncT(pt: vec3<f32>, disp: vec3<f32>, n: vec3<f32>, planePt: vec3<f32>, gamma: f32, eps: f32) -> f32 {
    let s0 = dot(n, pt - planePt) - eps;
    let s1 = s0 + dot(n, disp);
    if (s0 < 0.0) { return select(0.0, 1.0, s1 >= s0); }
    if (s1 >= 0.0) { return 1.0; }
    return clamp((s0 / (s0 - s1)) * gamma, 0.0, 1.0);
}

fn closestOnSeg(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    let ab = b - a;
    let denom = dot(ab, ab);
    if (denom <= 1.0e-18) { return a; }
    return a + ab * clamp(dot(p - a, ab) / denom, 0.0, 1.0);
}

@group(0) @binding(0) var<uniform> dt_u: BpUniforms;
@group(0) @binding(1) var<storage, read> dt_x: array<f32>;
@group(0) @binding(2) var<storage, read> dt_disp: array<f32>;
@group(0) @binding(3) var<storage, read> dt_filt: array<u32>;
@group(0) @binding(4) var<storage, read> dt_pairs: array<u32>;
@group(0) @binding(5) var<storage, read> dt_meta: array<u32>;
@group(0) @binding(6) var<storage, read_write> dt_frac: array<atomic<u32>>;

fn atomicMinFrac(vid: u32, t: f32) {
    if (t >= 1.0) { return; }
    atomicMin(&dt_frac[vid], bitcast<u32>(max(t, 0.0)));
}

@compute @workgroup_size(128)
fn bp_dat_trunc_vtee(
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let lid = lid_v.x;
    let wgVt = dt_meta[M_DAT_WG_VT];
    let gamma = dt_u.datGamma;

    if (wgid.x < wgVt) {
        let count = dt_meta[M_DAT_VT];
        let stride = wgVt * 128u;
        let base = dt_u.offDatVt;
        var pair = wgid.x * 128u + lid;
        while (pair < count) {
            let v0 = dt_pairs[base + pair * 2u];
            let f  = dt_pairs[base + pair * 2u + 1u];
            let fo = dt_u.offFaces + f * 3u;
            let v1 = dt_filt[fo]; let v2 = dt_filt[fo + 1u]; let v3 = dt_filt[fo + 2u];

            let p = ldV3_ro(&dt_x, v0);
            let t0 = ldV3_ro(&dt_x, v1); let t1 = ldV3_ro(&dt_x, v2); let t2 = ldV3_ro(&dt_x, v3);
            let dv = ldV3_ro(&dt_disp, v0);
            let dt0 = ldV3_ro(&dt_disp, v1); let dt1 = ldV3_ro(&dt_disp, v2); let dt2 = ldV3_ro(&dt_disp, v3);

            let pvLo = min(p, p + dv); let pvHi = max(p, p + dv);
            let trLo = min(min(t0, t0 + dt0), min(min(t1, t1 + dt1), min(t2, t2 + dt2)));
            let trHi = max(max(t0, t0 + dt0), max(max(t1, t1 + dt1), max(t2, t2 + dt2)));
            let eps = pairEps4(p, t0, t1, t2);
            let pad = vec3<f32>(2.0 * eps);
            if (all(pvLo - pad <= trHi) && all(trLo - pad <= pvHi)) {
                let cl = triClosest(t0, t1, t2, p);
                var best = certifyVT(p - cl, p, t0, t1, t2);
                if (!(best.ok && best.gap >= 2.0 * eps)) {
                    let faceN = featureCross(t1 - t0, t2 - t0);
                    let axes = array<vec3<f32>, 4>(faceN, cross(faceN, t1 - t0), cross(faceN, t2 - t0), cross(faceN, t2 - t1));
                    for (var a = 0u; a < 4u; a = a + 1u) {
                        let cand = certifyVT(axes[a], p, t0, t1, t2);
                        if (cand.ok && cand.gap > best.gap) { best = cand; }
                    }
                }
                if (best.ok && best.gap > 0.0) {
                    let vApp = max(-dot(best.n, dv), 0.0);
                    let tApp = max(0.0, max(dot(best.n, dt0), max(dot(best.n, dt1), dot(best.n, dt2))));
                    let planePt = divisionPlane(best.n, best.sup, best.gap, vApp, tApp, eps);
                    atomicMinFrac(v0, planeTruncT(p,  dv,   best.n, planePt, gamma, eps));
                    atomicMinFrac(v1, planeTruncT(t0, dt0, -best.n, planePt, gamma, eps));
                    atomicMinFrac(v2, planeTruncT(t1, dt1, -best.n, planePt, gamma, eps));
                    atomicMinFrac(v3, planeTruncT(t2, dt2, -best.n, planePt, gamma, eps));
                }
            }
            pair += stride;
        }
    } else {
        let wgEe = dt_meta[M_DAT_WG_EE];
        let count = dt_meta[M_DAT_EE];
        let stride = wgEe * 128u;
        let base = dt_u.offDatEe;
        var pair = (wgid.x - wgVt) * 128u + lid;
        while (pair < count) {
            let ea = dt_pairs[base + pair * 2u];
            let eb = dt_pairs[base + pair * 2u + 1u];
            let eao = dt_u.offEdges + ea * 2u;
            let ebo = dt_u.offEdges + eb * 2u;
            let ia0 = dt_filt[eao]; let ia1 = dt_filt[eao + 1u];
            let ib0 = dt_filt[ebo]; let ib1 = dt_filt[ebo + 1u];

            let a0 = ldV3_ro(&dt_x, ia0); let a1 = ldV3_ro(&dt_x, ia1);
            let b0 = ldV3_ro(&dt_x, ib0); let b1 = ldV3_ro(&dt_x, ib1);
            let da0 = ldV3_ro(&dt_disp, ia0); let da1 = ldV3_ro(&dt_disp, ia1);
            let db0 = ldV3_ro(&dt_disp, ib0); let db1 = ldV3_ro(&dt_disp, ib1);

            let aLo = min(min(a0, a0 + da0), min(a1, a1 + da1));
            let aHi = max(max(a0, a0 + da0), max(a1, a1 + da1));
            let bLo = min(min(b0, b0 + db0), min(b1, b1 + db1));
            let bHi = max(max(b0, b0 + db0), max(b1, b1 + db1));
            let eps = pairEps4(a0, a1, b0, b1);
            let pad = vec3<f32>(2.0 * eps);
            if (all(aLo - pad <= bHi) && all(bLo - pad <= aHi)) {
                let da = a1 - a0; let db = b1 - b0;
                let st = segClosestST(a0, a1, b0, b1, SMALL_LEN_EPS * SMALL_LEN_EPS);
                let axis0 = (a0 + da * st.x) - (b0 + db * st.y);
                var best = certifyEE(axis0, a0, a1, b0, b1);
                if (!(best.ok && best.gap >= 2.0 * eps)) {
                    let da2 = dot(da, da); let db2 = dot(db, db);
                    let axes = array<vec3<f32>, 7>(
                        featureCross(db, da),
                        a0 - closestOnSeg(a0, b0, b1),
                        a1 - closestOnSeg(a1, b0, b1),
                        closestOnSeg(b0, a0, a1) - b0,
                        closestOnSeg(b1, a0, a1) - b1,
                        select(vec3<f32>(0.0), axis0 - da * (dot(axis0, da) / da2), da2 > SMALL_LEN_EPS * SMALL_LEN_EPS),
                        select(vec3<f32>(0.0), axis0 - db * (dot(axis0, db) / db2), db2 > SMALL_LEN_EPS * SMALL_LEN_EPS),
                    );
                    for (var a = 0u; a < 7u; a = a + 1u) {
                        let cand = certifyEE(axes[a], a0, a1, b0, b1);
                        if (cand.ok && cand.gap > best.gap) { best = cand; }
                    }
                }
                if (best.ok && best.gap > 0.0) {
                    let aApp = max(0.0, max(-dot(best.n, da0), -dot(best.n, da1)));
                    let bApp = max(0.0, max(dot(best.n, db0), dot(best.n, db1)));
                    let planePt = divisionPlane(best.n, best.sup, best.gap, aApp, bApp, eps);
                    // Undirected EE truncates ALL 4 endpoints!
                    atomicMinFrac(ia0, planeTruncT(a0, da0,  best.n, planePt, gamma, eps));
                    atomicMinFrac(ia1, planeTruncT(a1, da1,  best.n, planePt, gamma, eps));
                    atomicMinFrac(ib0, planeTruncT(b0, db0, -best.n, planePt, gamma, eps));
                    atomicMinFrac(ib1, planeTruncT(b1, db1, -best.n, planePt, gamma, eps));
                }
            }
            pair += stride;
        }
    }
}

// =========================================================================
// 6. Predictor Init + DAT Commit & Two-Level Ball-Budget Check (6 storage bufs)
// =========================================================================

@group(0) @binding(0) var<uniform> cm_u: BpUniforms;
@group(0) @binding(1) var<storage, read> cm_target: array<f32>;
@group(0) @binding(2) var<storage, read_write> cm_cand: array<f32>;
@group(0) @binding(3) var<storage, read_write> cm_disp: array<f32>;
@group(0) @binding(4) var<storage, read_write> cm_frac: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> cm_ref: array<f32>;
@group(0) @binding(6) var<storage, read_write> cm_meta: array<atomic<u32>>;

fn ballBudget(pt: vec3<f32>, dir: vec3<f32>, ctr: vec3<f32>, radius: f32) -> f32 {
    let off = pt - ctr;
    let a = dot(dir, dir);
    let endOff = off + dir;
    if (dot(endOff, endOff) <= radius * radius || a <= 0.0) { return 1.0; }
    let b = 2.0 * dot(off, dir);
    let c = dot(off, off) - radius * radius;
    let disc = sqrt(max(b * b - 4.0 * a * c, 0.0));
    let root = select((-b + disc) / max(2.0 * a, 1.0e-30), -2.0 * c / max(b + disc, 1.0e-30), b >= 0.0);
    return clamp(root, 0.0, 1.0);
}

@compute @workgroup_size(64)
fn bp_pred_init_disp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i == 0u) {
        atomicStore(&cm_meta[M_PRED_ACTIVE], 0u);
    }
    let V = cm_u.V;
    if (i >= V) { return; }
    let cur = ldV3_rw(&cm_cand, i);
    let tgt = ldV3_ro(&cm_target, i) - vec3<f32>(0.0, cm_u.gravDisp, 0.0);
    stV3(&cm_disp, i, tgt - cur);
    atomicStore(&cm_frac[i], bitcast<u32>(1.0f));
}

// Exact CUDA dat_apply_kernel: applies planar frac, then clamps by BOTH outerRef & subRef ball budgets!
@compute @workgroup_size(64)
fn bp_commit_and_check(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let V = cm_u.V;
    if (i >= V) { return; }
    let cur = ldV3_rw(&cm_cand, i);
    let fPlanar = bitcast<f32>(atomicLoad(&cm_frac[i]));
    let dir = ldV3_rw(&cm_disp, i) * fPlanar;

    let oref = ldV3_ro(&cm_ref, i);
    let sref = ldV3_ro(&cm_ref, 2u * V + i);
    let rSub = cm_ref[V * 12u + i];

    let bo = ballBudget(cur, dir, oref, cm_u.datRadius);
    let bi = ballBudget(cur, dir, sref, rSub);
    let b = min(bo, bi);
    let nxt = cur + dir * b;
    stV3(&cm_cand, i, nxt);

    let outLim = cm_u.datRadius * (1.0 - 1.0e-5);
    let subLim = rSub * (1.0 - 1.0e-5);
    let dOut = nxt - oref;
    let dSub = nxt - sref;
    if (bo < 1.0 || dot(dOut, dOut) >= outLim * outLim) {
        atomicStore(&cm_meta[M_NEED_OUTER], 1u);
    } else if (bi < 1.0 || dot(dSub, dSub) >= subLim * subLim) {
        atomicStore(&cm_meta[M_NEED_NB], 1u);
    }

    // Track whether predictor still has remaining distance blocked only by ball budget
    if (b < 0.999) {
        let rem = (ldV3_ro(&cm_target, i) - vec3<f32>(0.0, cm_u.gravDisp, 0.0)) - nxt;
        if (dot(rem, rem) > 1.0e-10) {
            atomicStore(&cm_meta[M_PRED_ACTIVE], 1u);
        }
    }
}
