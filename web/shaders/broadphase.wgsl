// @SUBGROUP_ENABLE
// =========================================================================
// Pure-WGSL Broadphase & DAT Pipeline:
//   1. 16^3 Counting-Sort Spatial Hash (single-dispatch prefix sum, <100 KB)
//   2. CSR Topological + Rest-Exclusion Filter (binary search)
//   3. GPU SE(3) Rigid-Body Recentering (Higham polar decomposition + Chebyshev)
//   4. Two-Level Narrowband Compaction (outer -> tight grad_vt/ee & dat_vt/ee)
//   5. Exact NeDO-Matching DAT Separating Planes (fused VT+undirected EE)
//
// <= 8 storage buffers/stage & <= 4 KB workgroup memory (min WebGPU spec).
// =========================================================================

const HASH_X_MASK: i32 = 31;
const HASH_Y_MASK: i32 = 15;
const HASH_Z_MASK: i32 = 31;

// bpHash (array<atomic<u32>>, 98312 u32s = 393 KB, 32x16x32 grid, all sections vec4-aligned):
const H_F_COUNTS: u32  = 0u;       // 16384
const H_E_COUNTS: u32  = 16384u;   // 16384
const H_F_OFFSETS: u32 = 32768u;   // 16385 (+3 pad)
const H_E_OFFSETS: u32 = 49156u;   // 16385 (+3 pad)
const H_F_CURSORS: u32 = 65544u;   // 16384
const H_E_CURSORS: u32 = 81928u;   // 16384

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
const M_SE3_REJECTED: u32 = 29u;
const M_MAX_OUTER_R: u32 = 30u;
const M_OVF_STEP: u32    = 31u; // 1 when current pair lists overflowed -> zero ball budget until clean rebuild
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
const M_ADAPT_CAP: u32      = 42u; // bitcast f32 dynamic maxOuterR cap (0 = use uniform maxOuterR)
// SE(3) float matrix R[0..8] at 48..56, means[0..5] at 58..63, H[0..8] at 64..72:
const M_SE3_R: u32       = 48u;
const M_SE3_MEANS: u32   = 58u;
const M_SE3_H: u32       = 64u;
// Per-axis primitive extents, mesh AABB, and unwrapped cell bounds for 32x16x32 tight hash:
const M_MAX_EXT_F_X: u32 = 74u;
const M_MAX_EXT_F_Y: u32 = 75u;
const M_MAX_EXT_F_Z: u32 = 76u;
const M_MAX_EXT_E_X: u32 = 77u;
const M_MAX_EXT_E_Y: u32 = 78u;
const M_MAX_EXT_E_Z: u32 = 79u;
const M_MESH_LO_X: u32   = 80u;
const M_MESH_LO_Y: u32   = 81u;
const M_MESH_LO_Z: u32   = 82u;
const M_MESH_HI_X: u32   = 83u;
const M_MESH_HI_Y: u32   = 84u;
const M_MESH_HI_Z: u32   = 85u;
const M_CELL_F_MIN_X: u32 = 86u;
const M_CELL_F_MIN_Y: u32 = 87u;
const M_CELL_F_MIN_Z: u32 = 88u;
const M_CELL_F_MAX_X: u32 = 89u;
const M_CELL_F_MAX_Y: u32 = 90u;
const M_CELL_F_MAX_Z: u32 = 91u;
const M_CELL_E_MIN_X: u32 = 92u;
const M_CELL_E_MIN_Y: u32 = 93u;
const M_CELL_E_MIN_Z: u32 = 94u;
const M_CELL_E_MAX_X: u32 = 95u;
const M_CELL_E_MAX_Y: u32 = 96u;
const M_CELL_E_MAX_Z: u32 = 97u;

// bpIndirect (array<u32>, 64 u32s = 16 indirect slots of 4 u32s = 256 bytes):
const IND_HASH_PREP: u32  = 0u;   // byte 0   (wgF + wgE + wgV)
const IND_HASH_PRIM: u32  = 4u;   // byte 16  (wgF + wgE)
const IND_PREFIX_2: u32   = 8u;   // byte 32  (2 wgs: faces + edges)
const IND_QUERY_VTEE: u32 = 12u;  // byte 48  (wgSV + wgE)
const IND_NB_PREP: u32    = 20u;  // byte 80  (wgV)
const IND_NB_AABBS: u32   = 24u;  // byte 96  (wgF + wgE)
const IND_NB_VTEE: u32    = 28u;  // byte 112 (wgNbVt + wgNbEe)
const IND_GRAD_VTEE: u32  = 36u;  // byte 144 (wgGradVt + wgGradEe)
const IND_DAT_VTEE: u32   = 40u;  // byte 160 (wgDatVt + wgDatEe)
const IND_SE3_V: u32      = 44u;  // byte 176 (wgV)
const IND_SE3_1: u32      = 48u;  // byte 192 (1 wg)
const IND_PRED_V: u32     = 52u;  // byte 208 (wgV when predictor Pass 1 hit ball budget)
const IND_PRED_DAT: u32   = 56u;  // byte 224 (wgDatVt + wgDatEe for Pass 2)

struct BpUniforms {
    V: u32,
    F: u32,
    E: u32,
    surfV: u32,

    maxOuterVt: u32,
    maxOuterEe: u32,
    maxSubVt: u32,
    maxSubEe: u32,

    maxOuterR: f32,
    clothRadius: f32,
    datGamma: f32,
    calmOuterR: f32,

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

    // Analytic tabletop box derived from mesh.table (all zero when scene has no table):
    tableCenterY: f32,
    tableHalfX: f32,
    tableHalfY: f32,
    tableHalfZ: f32,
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
    let kx = u32(i32(floor(p.x * invCell)) & HASH_X_MASK);
    let ky = u32(i32(floor(p.y * invCell)) & HASH_Y_MASK);
    let kz = u32(i32(floor(p.z * invCell)) & HASH_Z_MASK);
    return kx | (ky << 5u) | (kz << 9u);
}

// =========================================================================
// 0. Fused Step Prepare (Body Contact + Inertial + StepAux Pack + Pred Init)
//    (2 uniforms + 8 storage buffers)
// =========================================================================

struct SimUniforms {
    vertexCount: u32,
    tetCount: u32,
    surfVertexCount: u32,
    surfFaceCount: u32,
    surfEdgeCount: u32,
    maxVtPairs: u32,
    maxEePairs: u32,
    numPoolGroups: u32,
    dt: f32,
    invDt2: f32,
    gravity: f32,
    mu: f32,
    lam: f32,
    alpha: f32,
    bodyRadius: f32,
    bodyStiffness: f32,
    clothRadius: f32,
    clothStiffness: f32,
    friction: f32,
    frictionEps: f32,
    queryRadius: f32,
    restExclRadius: f32,
    datGamma: f32,
    datRadius: f32,
    edgeParallelEps: f32,
    groundHalfX: f32,
    groundHalfY: f32,
    groundHalfZ: f32,
    grabVertex: u32,
    grabStiffness: f32,
    grabRadius: f32,
    sphereRadius: f32,
    grabTargetX: f32,
    grabTargetY: f32,
    grabTargetZ: f32,
    sphereTurn: f32,
    maxContribs: u32,
    wgRefit: u32,
    bodyFriction: f32,
    topologicalRings: u32,
    massDamping: f32,
    relDamping: f32,
    sleepSpeed: f32,
    sleepFactor: f32,
};

@group(0) @binding(0) var<uniform> ps_u: SimUniforms;
@group(0) @binding(1) var<storage, read> ps_pos: array<f32>;
@group(0) @binding(2) var<storage, read> ps_vel: array<f32>;
@group(0) @binding(3) var<storage, read_write> ps_cand: array<f32>;
@group(0) @binding(4) var<storage, read_write> ps_disp: array<f32>;
@group(0) @binding(5) var<storage, read_write> ps_frac: array<u32>;
@group(0) @binding(6) var<storage, read_write> ps_stepAux: array<f32>;
@group(0) @binding(7) var<storage, read_write> ps_meta: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> ps_scalars: SimScalars;
@group(0) @binding(9) var<uniform> ps_bp: BpUniforms;

fn ps_queryBox(p: vec3<f32>, c: vec3<f32>, b: vec3<f32>) -> array<vec3<f32>, 2> {
    let lp = p - c;
    let q = clamp(lp, -b, b);
    let diff = lp - q;
    let d2 = dot(diff, diff);
    if (d2 > 1.0e-18) {
        return array<vec3<f32>, 2>(c + q, diff * inverseSqrt(d2));
    }
    let dxPos = b.x - lp.x;
    let dxNeg = lp.x + b.x;
    let dyPos = b.y - lp.y;
    let dyNeg = lp.y + b.y;
    let dzPos = b.z - lp.z;
    let dzNeg = lp.z + b.z;

    var best = dyPos;
    var closest = vec3<f32>(p.x, c.y + b.y, p.z);
    var normal = vec3<f32>(0.0, 1.0, 0.0);

    if (dyNeg < best) { best = dyNeg; closest = vec3<f32>(p.x, c.y - b.y, p.z); normal = vec3<f32>(0.0, -1.0, 0.0); }
    if (dxPos < best) { best = dxPos; closest = vec3<f32>(c.x + b.x, p.y, p.z); normal = vec3<f32>(1.0, 0.0, 0.0); }
    if (dxNeg < best) { best = dxNeg; closest = vec3<f32>(c.x - b.x, p.y, p.z); normal = vec3<f32>(-1.0, 0.0, 0.0); }
    if (dzPos < best) { best = dzPos; closest = vec3<f32>(p.x, p.y, c.z + b.z); normal = vec3<f32>(0.0, 0.0, 1.0); }
    if (dzNeg < best) { closest = vec3<f32>(p.x, p.y, c.z - b.z); normal = vec3<f32>(0.0, 0.0, -1.0); }
    return array<vec3<f32>, 2>(closest, normal);
}

fn ps_closestBody(p: vec3<f32>) -> array<vec3<f32>, 2> {
    let ground = ps_queryBox(
        p,
        vec3<f32>(0.0, -ps_u.groundHalfY, 0.0),
        vec3<f32>(ps_u.groundHalfX, ps_u.groundHalfY, ps_u.groundHalfZ),
    );
    if (ps_u.tetCount > 0u) {
        return ground;
    }
    let groundSd = dot(p - ground[0], ground[1]);
    if (ps_u.sphereRadius > 0.0) {
        let center = vec3<f32>(0.0, ps_u.sphereRadius, 0.0);
        let d = p - center;
        let d2 = dot(d, d);
        let dist = sqrt(d2);
        let sphereSd = dist - ps_u.sphereRadius;
        if (sphereSd < groundSd) {
            let n = select(vec3<f32>(0.0, 1.0, 0.0), d / dist, d2 > 1.0e-18);
            return array<vec3<f32>, 2>(center + n * ps_u.sphereRadius, n);
        }
        return ground;
    }
    if (ps_bp.tableHalfY > 0.0) {
        let table = ps_queryBox(
            p,
            vec3<f32>(0.0, ps_bp.tableCenterY, 0.0),
            vec3<f32>(ps_bp.tableHalfX, ps_bp.tableHalfY, ps_bp.tableHalfZ),
        );
        let tableSd = dot(p - table[0], table[1]);
        if (tableSd < groundSd) {
            return table;
        }
    }
    return ground;
}

@compute @workgroup_size(64)
fn bp_prepare_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i == 0u) {
        atomicStore(&ps_scalars.invertedTets, 0u);
        atomicStore(&ps_scalars.lowestYU32, f2o(1.0e9));
        atomicStore(&ps_scalars.maxSpeedSqU32, 0u);
        atomicStore(&ps_scalars.vtOverflow, atomicLoad(&ps_meta[M_VT_OVF]));
        atomicStore(&ps_scalars.eeOverflow, atomicLoad(&ps_meta[M_EE_OVF]));
        atomicStore(&ps_scalars.contribCount, 0u);
        atomicStore(&ps_scalars.contribOverflow, 0u);
        atomicStore(&ps_scalars.detectCount, atomicLoad(&ps_meta[M_OUTER_REFS]));

        atomicStore(&ps_meta[M_NEED_OUTER], 0u);
        atomicStore(&ps_meta[M_NEED_NB], 0u);
        atomicStore(&ps_meta[M_PRED_ACTIVE], 0u);
        atomicStore(&ps_meta[M_SE3_MAX_D0], f2o(0.0));
        atomicStore(&ps_meta[M_SE3_MAX_P0_OLD], f2o(0.0));
        atomicStore(&ps_meta[M_SE3_MAX_P0], f2o(0.0));
        atomicStore(&ps_meta[M_SE3_MAX_B], f2o(0.0));
        atomicStore(&ps_meta[M_SE3_LO_X], f2o(1.0e30));
        atomicStore(&ps_meta[M_SE3_LO_Y], f2o(1.0e30));
        atomicStore(&ps_meta[M_SE3_LO_Z], f2o(1.0e30));
        atomicStore(&ps_meta[M_SE3_HI_X], f2o(-1.0e30));
        atomicStore(&ps_meta[M_SE3_HI_Y], f2o(-1.0e30));
        atomicStore(&ps_meta[M_SE3_HI_Z], f2o(-1.0e30));
    }
    if (i < 15u) {
        atomicStore(&ps_meta[M_SE3_MEANS + i], bitcast<u32>(0.0f));
    }
    let V = ps_u.vertexCount;
    if (i >= V) { return; }

    let x = ldV3_ro(&ps_pos, i);
    let v = ldV3_ro(&ps_vel, i);
    let inert = x + ps_u.dt * v;
    let gravDisp = ps_u.gravity * ps_u.dt * ps_u.dt;
    let tgt = inert - vec3<f32>(0.0, gravDisp, 0.0);

    stV3(&ps_cand, i, x);
    stV3(&ps_disp, i, tgt - x);
    ps_frac[i] = bitcast<u32>(1.0f);

    let bc = ps_closestBody(x);
    // Interleaved 12-float per-vertex dynamic slice: [cur.xyz, inertial.xyz, bPt.xyz, bN.xyz]
    let dOff = 5u * V + i * 12u;
    ps_stepAux[dOff + 0u] = x.x;     ps_stepAux[dOff + 1u] = x.y;     ps_stepAux[dOff + 2u] = x.z;
    ps_stepAux[dOff + 3u] = inert.x; ps_stepAux[dOff + 4u] = inert.y; ps_stepAux[dOff + 5u] = inert.z;
    ps_stepAux[dOff + 6u] = bc[0].x; ps_stepAux[dOff + 7u] = bc[0].y; ps_stepAux[dOff + 8u] = bc[0].z;
    ps_stepAux[dOff + 9u] = bc[1].x; ps_stepAux[dOff + 10u] = bc[1].y; ps_stepAux[dOff + 11u] = bc[1].z;
}

// =========================================================================
// 1. Incremental SE(3) Rigid Recentering (4 storage bufs; used on tet bodies)
// =========================================================================

@group(0) @binding(0) var<uniform> s_u: BpUniforms;
@group(0) @binding(1) var<storage, read> s_pos: array<f32>;
@group(0) @binding(2) var<storage, read> s_stepAux: array<f32>;
@group(0) @binding(3) var<storage, read_write> s_ref: array<f32>;
@group(0) @binding(4) var<storage, read_write> s_meta: array<atomic<u32>>;

var<workgroup> se3_smem0: array<vec4<f32>, 64>;
var<workgroup> se3_smem1: array<vec4<f32>, 64>;
var<workgroup> se3_smem2: array<vec4<f32>, 64>;

fn se3_ldInert(V: u32, i: u32) -> vec3<f32> {
    let o = 5u * V + i * 12u + 3u;
    return vec3<f32>(s_stepAux[o], s_stepAux[o + 1u], s_stepAux[o + 2u]);
}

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

fn clampedSe3Half(a: vec3<f32>, b: vec3<f32>, outerR: f32) -> vec3<f32> {
    let half = 0.5 * (b - a);
    let maxSh = 0.85 * outerR;
    let h2 = dot(half, half);
    if (h2 > maxSh * maxSh) {
        return half * (maxSh * inverseSqrt(h2));
    }
    return half;
}

// Computes max dist^2 to outerRef + incremental SE(3) means (skips when outer invalid or latched)
@compute @workgroup_size(64)
fn bp_se3_means_check(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let outerValid = (atomicLoad(&s_meta[M_OUTER_VALID]) != 0u) && (atomicLoad(&s_meta[M_SE3_REJECTED]) == 0u);
    let lid = lid_v.x;
    let i = gid.x;
    let V = s_u.V;

    var dm = 0.0;
    var dp = 0.0;
    var needGrow = false;
    var rb = vec3<f32>(0.0);
    var mid = vec3<f32>(0.0);
    if (outerValid && i < V) {
        let a = ldV3_ro(&s_pos, i);
        let b = se3_ldInert(V, i) - vec3<f32>(0.0, s_u.gravDisp, 0.0);
        let oref = ldV3_rw(&s_ref, i);
        let rOut = s_ref[13u * V + i];
        let invR2 = 1.0 / max(rOut * rOut, 1.0e-12);
        let ba = b - a;
        let capBits = atomicLoad(&s_meta[M_ADAPT_CAP]);
        let capR = select(bitcast<f32>(capBits), s_u.maxOuterR, capBits == 0u);
        if (dot(ba, ba) > (1.35 * rOut) * (1.35 * rOut) && rOut < capR * 0.95) {
            needGrow = true;
        }
        let ch = clampedSe3Half(a, b, rOut);
        let bClamped = a + 2.0 * ch;
        let da = a - oref;
        let db = bClamped - oref;
        dp = dot(da, da) * invR2;
        dm = max(dp, dot(db, db) * invR2);
        rb = ldV3_rw(&s_ref, V + i);
        mid = a + ch;
    }
    if (needGrow) {
        atomicStore(&s_meta[M_NEED_OUTER], 1u);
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
        let b = se3_ldInert(V, i) - vec3<f32>(0.0, s_u.gravDisp, 0.0);
        let rb = ldV3_rw(&s_ref, V + i);
        let rOut = s_ref[13u * V + i];
        let d = (a + clampedSe3Half(a, b, rOut)) - mc;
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
        let b = se3_ldInert(V, i) - vec3<f32>(0.0, s_u.gravDisp, 0.0);
        let rOut = s_ref[13u * V + i];
        let bClamped = a + 2.0 * clampedSe3Half(a, b, rOut);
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
        let b = se3_ldInert(V, i) - vec3<f32>(0.0, s_u.gravDisp, 0.0);
        let rOut = s_ref[13u * V + i];
        let invR2 = 1.0 / max(rOut * rOut, 1.0e-12);
        let bClamped = a + 2.0 * clampedSe3Half(a, b, rOut);
        let d0v = a - nr;
        let d1v = bClamped - nr;
        lp0 = dot(d0v, d0v) * invR2;
        lboth = max(lp0, dot(d1v, d1v) * invR2);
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
    let cap2  = 0.99 * 0.99;
    let accept = (maxP0 < cap2) && (maxB < oldD0);
    if (!accept) {
        if (i == 0u) {
            // Latch rejection until the next outer rebuild so local deformations don't spam SE(3) every step
            atomicStore(&s_meta[M_SE3_REJECTED], 1u);
            let oldP0 = o2f(atomicLoad(&s_meta[M_SE3_MAX_P0_OLD]));
            if (oldP0 >= cap2) {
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
    let rejected = atomicLoad(&si_meta[M_SE3_REJECTED]) != 0u;
    let needOuter = atomicLoad(&si_meta[M_NEED_OUTER]) != 0u;
    let d0 = o2f(atomicLoad(&si_meta[M_SE3_MAX_D0]));
    let doSe3 = outerValid && !rejected && !needOuter && (d0 >= 0.78 * 0.78);
    if (!outerValid) {
        atomicStore(&si_meta[M_NEED_OUTER], 1u);
    }
    setIndirectSlot(&si_ind, IND_SE3_V, select(0u, si_u.wgV, doSe3));
    setIndirectSlot(&si_ind, IND_SE3_1, select(0u, 1u, doSe3));
}

// Single indirect setup for both outer hash and inner narrowband refreshes.
@compute @workgroup_size(1)
fn bp_set_outer_indirect() {
    let needOuter = (atomicLoad(&si_meta[M_NEED_OUTER]) != 0u) || (atomicLoad(&si_meta[M_OUTER_VALID]) == 0u);
    let needNb = (!needOuter) && ((atomicLoad(&si_meta[M_NEED_NB]) != 0u) || (atomicLoad(&si_meta[M_NB_VALID]) == 0u));

    // Clear Pass-2 indirect slots whenever refresh runs; bp_nb_finalize arms them if M_PRED_ACTIVE != 0.
    setIndirectSlot(&si_ind, IND_PRED_V,   0u);
    setIndirectSlot(&si_ind, IND_PRED_DAT, 0u);

    if (needOuter) {
        atomicStore(&si_meta[M_SE3_REJECTED], 0u);
        atomicStore(&si_meta[M_MAX_EXT_F], f2o(0.0));
        atomicStore(&si_meta[M_MAX_EXT_E], f2o(0.0));
        atomicStore(&si_meta[M_MAX_OUTER_R], f2o(0.0));
        atomicStore(&si_meta[M_MAX_EXT_F_X], 0u);
        atomicStore(&si_meta[M_MAX_EXT_F_Y], 0u);
        atomicStore(&si_meta[M_MAX_EXT_F_Z], 0u);
        atomicStore(&si_meta[M_MAX_EXT_E_X], 0u);
        atomicStore(&si_meta[M_MAX_EXT_E_Y], 0u);
        atomicStore(&si_meta[M_MAX_EXT_E_Z], 0u);
        atomicStore(&si_meta[M_MESH_LO_X], f2o(1.0e30));
        atomicStore(&si_meta[M_MESH_LO_Y], f2o(1.0e30));
        atomicStore(&si_meta[M_MESH_LO_Z], f2o(1.0e30));
        atomicStore(&si_meta[M_MESH_HI_X], f2o(-1.0e30));
        atomicStore(&si_meta[M_MESH_HI_Y], f2o(-1.0e30));
        atomicStore(&si_meta[M_MESH_HI_Z], f2o(-1.0e30));
        atomicStore(&si_meta[M_OUTER_VT], 0u);
        atomicStore(&si_meta[M_OUTER_EE], 0u);
        // Outer query emits grad & dat pairs directly (skipping narrowband rebuild on outer steps)
        atomicStore(&si_meta[M_GRAD_VT], 0u);
        atomicStore(&si_meta[M_GRAD_EE], 0u);
        atomicStore(&si_meta[M_DAT_VT], 0u);
        atomicStore(&si_meta[M_DAT_EE], 0u);
        atomicStore(&si_meta[M_OUTER_RAN], 1u);
        atomicStore(&si_meta[M_NB_RAN], 1u);
        atomicAdd(&si_meta[M_OUTER_REFS], 1u);

        // 8 lanes/query (8 queries per 64-thread workgroup) -> balances tail stragglers with high occupancy
        let wgSVq = (si_u.surfV + 7u) >> 3u;
        let wgEq  = (si_u.E + 7u) >> 3u;
        setIndirectSlot(&si_ind, IND_HASH_PREP,  si_u.wgFE + si_u.wgV);
        setIndirectSlot(&si_ind, IND_HASH_PRIM,  si_u.wgFE);
        setIndirectSlot(&si_ind, IND_PREFIX_2,   2u);
        setIndirectSlot(&si_ind, IND_QUERY_VTEE, wgSVq + wgEq);
        setIndirectSlot(&si_ind, IND_NB_PREP,    0u);
        setIndirectSlot(&si_ind, IND_NB_AABBS,   0u);
        setIndirectSlot(&si_ind, IND_NB_VTEE,    0u);
    } else if (needNb) {
        atomicStore(&si_meta[M_GRAD_VT], 0u);
        atomicStore(&si_meta[M_GRAD_EE], 0u);
        atomicStore(&si_meta[M_DAT_VT], 0u);
        atomicStore(&si_meta[M_DAT_EE], 0u);
        atomicStore(&si_meta[M_OUTER_RAN], 0u);
        atomicStore(&si_meta[M_NB_RAN], 1u);

        let ovt = atomicLoad(&si_meta[M_OUTER_VT]);
        let oee = atomicLoad(&si_meta[M_OUTER_EE]);
        let wgVt = select(0u, min((ovt + 127u) / 128u, 2048u), ovt > 0u);
        let wgEe = select(0u, min((oee + 127u) / 128u, 2048u), oee > 0u);
        atomicStore(&si_meta[M_NB_WG_VT], wgVt);
        atomicStore(&si_meta[M_NB_WG_EE], wgEe);

        setIndirectSlot(&si_ind, IND_HASH_PREP,  0u);
        setIndirectSlot(&si_ind, IND_HASH_PRIM,  0u);
        setIndirectSlot(&si_ind, IND_PREFIX_2,   0u);
        setIndirectSlot(&si_ind, IND_QUERY_VTEE, 0u);
        setIndirectSlot(&si_ind, IND_NB_PREP,    si_u.wgV);
        setIndirectSlot(&si_ind, IND_NB_AABBS,   si_u.wgFE);
        setIndirectSlot(&si_ind, IND_NB_VTEE,    wgVt + wgEe);
    } else {
        atomicStore(&si_meta[M_OUTER_RAN], 0u);
        atomicStore(&si_meta[M_NB_RAN], 0u);
        setIndirectSlot(&si_ind, IND_HASH_PREP,  0u);
        setIndirectSlot(&si_ind, IND_HASH_PRIM,  0u);
        setIndirectSlot(&si_ind, IND_PREFIX_2,   0u);
        setIndirectSlot(&si_ind, IND_QUERY_VTEE, 0u);
        setIndirectSlot(&si_ind, IND_NB_PREP,    0u);
        setIndirectSlot(&si_ind, IND_NB_AABBS,   0u);
        setIndirectSlot(&si_ind, IND_NB_VTEE,    0u);
    }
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
@group(0) @binding(7) var<storage, read> h_stepAux: array<f32>;

var<workgroup> h_maxSmem: array<f32, 64>;
var<workgroup> h_loSmem: array<vec3<f32>, 64>;
var<workgroup> h_hiSmem: array<vec3<f32>, 64>;
var<workgroup> h_scanSmem: array<u32, 256>;

// Narrowband sub-radius heuristics shared by outer-hash prep and inner-only narrowband prep.
// Floor of 1.8 mm (clamped to rOut) avoids single-vertex L-BFGS clipping spikes while keeping narrowband tight.
fn computeSubRadiusBuild(predMove: f32, optMove: f32, velMove: f32, rOut: f32) -> f32 {
    let minR = min(0.0018, rOut);
    // Boost rSub from velocity only when Pass 1 was ball-clamped (velMove > 1.8 * predMove) so
    // resting/normal folds stay tight while fast drag / free-fall opens up immediately for Pass 2.
    let clippedVel = select(0.0, 1.05 * velMove, velMove > 1.8 * predMove);
    let dispR = max(max(2.2 * optMove, 1.5 * predMove), clippedVel) + 0.0005;
    return clamp(dispR, minR, rOut);
}

fn computeSubRadiusExpand(moved: f32, oldSubR: f32, rOut: f32) -> f32 {
    var r = min(oldSubR, rOut);
    if (moved >= r * 0.70) {
        r = min(rOut, max(r * 3.0, moved * 2.2 + 0.0010));
    }
    return r;
}

// Pass 1: Fused outerRef copy + unsorted face & edge centers/AABBs + per-axis max extent & mesh AABB
fn bp_hash_prep_impl(lid_v: vec3<u32>, wgid: vec3<u32>, isMidStep: bool) {
    let lid = lid_v.x;
    let wgF = h_u.wgF;
    let wgFE = h_u.wgFE;
    var ext = 0.0;
    var vLo = vec3<f32>(1.0e30);
    var vHi = vec3<f32>(0.0);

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
            vHi = hi - lo;
            ext = maxComp3(vHi);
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
            vHi = hi - lo;
            ext = maxComp3(vHi);
        }
    } else {
        vHi = vec3<f32>(-1.0e30);
        let v = (wgid.x - wgFE) * 64u + lid;
        let V = h_u.V;
        if (v < V) {
            let x = ldV3_ro(&h_x, v);
            vLo = x;
            vHi = x;
            let capBits = atomicLoad(&h_meta[M_ADAPT_CAP]);
            let capR = select(bitcast<f32>(capBits), h_u.maxOuterR, capBits == 0u);
            let calmR = min(h_u.calmOuterR, capR);
            let dOff = 5u * V + v * 12u;
            let cur = vec3<f32>(h_stepAux[dOff + 0u], h_stepAux[dOff + 1u], h_stepAux[dOff + 2u]);
            let inrt = vec3<f32>(h_stepAux[dOff + 3u], h_stepAux[dOff + 4u], h_stepAux[dOff + 5u]);
            // WHY: 8 substeps (~27 ms at dt=1/300) + 1.5 mm floor grows moving regions in unison so they
            // amortize outer rebuilds instead of staggering; 0.90 decay / 0.85->2x hysteresis avoids thrashing.
            let stepMove = max(length(x - cur), length(inrt - cur));
            let velR = 8.0 * stepMove + 0.0015;
            var newOutR = clamp(velR, calmR, capR);
            if (atomicLoad(&h_meta[M_OUTER_VALID]) != 0u) {
                let prevMove = length(x - ldV3_rw(&h_ref, v));
                let oldOutR = h_ref[13u * V + v];
                var r = max(velR, oldOutR * 0.90);
                if (prevMove >= 0.85 * oldOutR) {
                    r = max(r, oldOutR * 2.0);
                }
                newOutR = clamp(r, calmR, capR);
            }
            stV3(&h_ref, v, x);
            stV3(&h_ref, V + v, x);
            h_ref[13u * V + v] = newOutR;
            // Update narrowband subRef & rSub directly so outer query emits grad/dat in one pass;
            // preserve expand semantics and prevPostPred (ref[3V..]) on mid-step outer rebuilds.
            let useExpand = isMidStep && (atomicLoad(&h_meta[M_NB_VALID]) != 0u);
            if (useExpand) {
                let moved = length(x - ldV3_rw(&h_ref, 2u * V + v));
                h_ref[12u * V + v] = computeSubRadiusExpand(moved, h_ref[12u * V + v], newOutR);
                stV3(&h_ref, 2u * V + v, x);
            } else {
                let usePrev = atomicLoad(&h_meta[M_HAS_PREV]) != 0u;
                let predMove = length(x - cur);
                let velMove = length(inrt - cur);
                let optMove = select(0.0, length(cur - ldV3_rw(&h_ref, 3u * V + v)), usePrev);
                h_ref[12u * V + v] = computeSubRadiusBuild(predMove, optMove, velMove, newOutR);
                stV3(&h_ref, 2u * V + v, x);
                stV3(&h_ref, 3u * V + v, x);
            }
            ext = newOutR;
        }
    }

    h_maxSmem[lid] = ext;
    h_loSmem[lid] = vLo;
    h_hiSmem[lid] = vHi;
    workgroupBarrier();
    for (var k = 32u; k > 0u; k >>= 1u) {
        if (lid < k) {
            h_maxSmem[lid] = max(h_maxSmem[lid], h_maxSmem[lid + k]);
            h_loSmem[lid] = min(h_loSmem[lid], h_loSmem[lid + k]);
            h_hiSmem[lid] = max(h_hiSmem[lid], h_hiSmem[lid + k]);
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        if (wgid.x < wgF) {
            if (h_maxSmem[0] > 0.0) {
                atomicMax(&h_meta[M_MAX_EXT_F], f2o(h_maxSmem[0]));
                atomicMax(&h_meta[M_MAX_EXT_F_X], bitcast<u32>(h_hiSmem[0].x));
                atomicMax(&h_meta[M_MAX_EXT_F_Y], bitcast<u32>(h_hiSmem[0].y));
                atomicMax(&h_meta[M_MAX_EXT_F_Z], bitcast<u32>(h_hiSmem[0].z));
            }
        } else if (wgid.x < wgFE) {
            if (h_maxSmem[0] > 0.0) {
                atomicMax(&h_meta[M_MAX_EXT_E], f2o(h_maxSmem[0]));
                atomicMax(&h_meta[M_MAX_EXT_E_X], bitcast<u32>(h_hiSmem[0].x));
                atomicMax(&h_meta[M_MAX_EXT_E_Y], bitcast<u32>(h_hiSmem[0].y));
                atomicMax(&h_meta[M_MAX_EXT_E_Z], bitcast<u32>(h_hiSmem[0].z));
            }
        } else {
            if (h_maxSmem[0] > 0.0) {
                atomicMax(&h_meta[M_MAX_OUTER_R], f2o(h_maxSmem[0]));
                atomicMin(&h_meta[M_MESH_LO_X], f2o(h_loSmem[0].x));
                atomicMin(&h_meta[M_MESH_LO_Y], f2o(h_loSmem[0].y));
                atomicMin(&h_meta[M_MESH_LO_Z], f2o(h_loSmem[0].z));
                atomicMax(&h_meta[M_MESH_HI_X], f2o(h_hiSmem[0].x));
                atomicMax(&h_meta[M_MESH_HI_Y], f2o(h_hiSmem[0].y));
                atomicMax(&h_meta[M_MESH_HI_Z], f2o(h_hiSmem[0].z));
            }
        }
    }
}

@compute @workgroup_size(64)
fn bp_hash_prep_build(
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    bp_hash_prep_impl(lid_v, wgid, false);
}

@compute @workgroup_size(64)
fn bp_hash_prep_expand(
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    bp_hash_prep_impl(lid_v, wgid, true);
}

// Pass 2: Compute 32x16x32 tight non-wrapping hash keys & increment face/edge histograms
@compute @workgroup_size(64)
fn bp_hash_keys_hist(
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let lid = lid_v.x;
    let wgF = h_u.wgF;
    let meshLo = vec3<f32>(
        o2f(atomicLoad(&h_meta[M_MESH_LO_X])),
        o2f(atomicLoad(&h_meta[M_MESH_LO_Y])),
        o2f(atomicLoad(&h_meta[M_MESH_LO_Z])),
    );
    let meshHi = vec3<f32>(
        o2f(atomicLoad(&h_meta[M_MESH_HI_X])),
        o2f(atomicLoad(&h_meta[M_MESH_HI_Y])),
        o2f(atomicLoad(&h_meta[M_MESH_HI_Z])),
    );
    let span = max(meshHi - meshLo, vec3<f32>(0.0));
    // Guarantee zero hash wrap-around on all 3 axes (span < (30, 14, 30) cells)
    let noWrapCell = max(span.x / 30.0, max(span.y / 14.0, span.z / 30.0)) * 1.001 + 1.0e-5;
    let calmQ = 2.0 * h_u.calmOuterR + h_u.clothRadius;

    if (wgid.x < wgF) {
        let f = wgid.x * 64u + lid;
        let ext = o2f(atomicLoad(&h_meta[M_MAX_EXT_F]));
        let cell = max(max(calmQ + 0.30 * ext, noWrapCell), 0.004);
        let invCell = 1.0 / cell;
        if (f == 0u) {
            atomicStore(&h_meta[M_INV_CELL_F], bitcast<u32>(invCell));
            atomicStore(&h_meta[M_CELL_F_MIN_X], bitcast<u32>(i32(floor(meshLo.x * invCell))));
            atomicStore(&h_meta[M_CELL_F_MIN_Y], bitcast<u32>(i32(floor(meshLo.y * invCell))));
            atomicStore(&h_meta[M_CELL_F_MIN_Z], bitcast<u32>(i32(floor(meshLo.z * invCell))));
            atomicStore(&h_meta[M_CELL_F_MAX_X], bitcast<u32>(i32(floor(meshHi.x * invCell))));
            atomicStore(&h_meta[M_CELL_F_MAX_Y], bitcast<u32>(i32(floor(meshHi.y * invCell))));
            atomicStore(&h_meta[M_CELL_F_MAX_Z], bitcast<u32>(i32(floor(meshHi.z * invCell))));
        }
        if (f >= h_u.F) { return; }
        let o = f * 10u;
        let ctr = vec3<f32>(h_prim[o], h_prim[o + 1u], h_prim[o + 2u]);
        let key = hashCellKey(ctr, invCell);
        h_prim[o + 9u] = bitcast<f32>(key);
        atomicAdd(&h_hash[H_F_COUNTS + key], 1u);
    } else {
        let e = (wgid.x - wgF) * 64u + lid;
        let ext = o2f(atomicLoad(&h_meta[M_MAX_EXT_E]));
        let cell = max(max(calmQ + 0.30 * ext, noWrapCell), 0.004);
        let invCell = 1.0 / cell;
        if (e == 0u) {
            atomicStore(&h_meta[M_INV_CELL_E], bitcast<u32>(invCell));
            atomicStore(&h_meta[M_CELL_E_MIN_X], bitcast<u32>(i32(floor(meshLo.x * invCell))));
            atomicStore(&h_meta[M_CELL_E_MIN_Y], bitcast<u32>(i32(floor(meshLo.y * invCell))));
            atomicStore(&h_meta[M_CELL_E_MIN_Z], bitcast<u32>(i32(floor(meshLo.z * invCell))));
            atomicStore(&h_meta[M_CELL_E_MAX_X], bitcast<u32>(i32(floor(meshHi.x * invCell))));
            atomicStore(&h_meta[M_CELL_E_MAX_Y], bitcast<u32>(i32(floor(meshHi.y * invCell))));
            atomicStore(&h_meta[M_CELL_E_MAX_Z], bitcast<u32>(i32(floor(meshHi.z * invCell))));
        }
        if (e >= h_u.E) { return; }
        let o = h_u.offUnsortedE + e * 10u;
        let ctr = vec3<f32>(h_prim[o], h_prim[o + 1u], h_prim[o + 2u]);
        let key = hashCellKey(ctr, invCell);
        h_prim[o + 9u] = bitcast<f32>(key);
        atomicAdd(&h_hash[H_E_COUNTS + key], 1u);
    }
}

// Pass 3: SINGLE-DISPATCH 32x16x32 prefix sum (2 WGs x 256 threads, non-atomic vec4<u32>!)
@group(0) @binding(0) var<storage, read_write> pf_hash: array<vec4<u32>>;

@compute @workgroup_size(256)
fn bp_hash_prefix_fused(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let lid = lid_v.x;
    let isEdge = wgid.x >= 1u;
    let cntBase = select(0u,     4096u,  isEdge);
    let offBase = select(8192u,  12289u, isEdge);
    let curBase = select(16386u, 20482u, isEdge);

    let vBase = lid * 16u;
    var cs: array<vec4<u32>, 16>;
    var sum = 0u;
    for (var t = 0u; t < 16u; t = t + 1u) {
        let c = pf_hash[cntBase + vBase + t];
        cs[t] = c;
        sum += c.x + c.y + c.z + c.w;
    }

    h_scanSmem[lid] = sum;
    workgroupBarrier();
    for (var off = 1u; off < 256u; off <<= 1u) {
        let v = select(0u, h_scanSmem[lid - off], lid >= off);
        workgroupBarrier();
        h_scanSmem[lid] += v;
        workgroupBarrier();
    }

    var r = h_scanSmem[lid] - sum;
    for (var t = 0u; t < 16u; t = t + 1u) {
        let c = cs[t];
        let o = vec4<u32>(r, r + c.x, r + c.x + c.y, r + c.x + c.y + c.z);
        let s = c.x + c.y + c.z + c.w;
        r += s;
        pf_hash[offBase + vBase + t] = o;
        pf_hash[curBase + vBase + t] = o;
        if (s != 0u) {
            pf_hash[cntBase + vBase + t] = vec4<u32>(0u);
        }
    }
    if (lid == 255u) {
        pf_hash[offBase + 4096u] = vec4<u32>(r, 0u, 0u, 0u);
    }
}

// Pass 4: Scatter sorted faces & edges into HOT 16B f16 AABB+radius stream + compact cold payload
@compute @workgroup_size(64)
fn bp_hash_scatter(
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let lid = lid_v.x;
    let wgF = h_u.wgF;
    let rSubBase = 12u * h_u.V;
    let rOutBase = 13u * h_u.V;
    let offHotF = h_u.offUnsortedE + h_u.E * 10u;
    let offHotE = offHotF + h_u.F * 4u;
    if (wgid.x < wgF) {
        let f = wgid.x * 64u + lid;
        if (f >= h_u.F) { return; }
        let uo = f * 10u;
        let key = bitcast<u32>(h_prim[uo + 9u]);
        let dst = atomicAdd(&h_hash[H_F_CURSORS + key], 1u);
        let fo = h_u.offFaces + f * 3u;
        let v0 = h_filt[fo]; let v1 = h_filt[fo + 1u]; let v2 = h_filt[fo + 2u];
        let p0 = ldV3_ro(&h_x, v0); let p1 = ldV3_ro(&h_x, v1); let p2 = ldV3_ro(&h_x, v2);
        let lo = vec3<f32>(h_prim[uo + 3u], h_prim[uo + 4u], h_prim[uo + 5u]);
        let hi = vec3<f32>(h_prim[uo + 6u], h_prim[uo + 7u], h_prim[uo + 8u]);
        // Conservative f16 AABB padding (1 ULP at |x| is < 0.001*|x|, pad by 0.002*|x| + 1e-4)
        let loP = lo - max(abs(lo) * 0.002, vec3<f32>(1.0e-4));
        let hiP = hi + max(abs(hi) * 0.002, vec3<f32>(1.0e-4));
        let rOutF = max(h_ref[rOutBase + v0], max(h_ref[rOutBase + v1], h_ref[rOutBase + v2]));
        let rSubF = max(h_ref[rSubBase + v0], max(h_ref[rSubBase + v1], h_ref[rSubBase + v2]));
        let rPack = pack2x16float(vec2<f32>(rOutF * 1.002 + 1.0e-5, rSubF * 1.002 + 1.0e-5));
        let ho = offHotF + dst * 4u;
        h_prim[ho + 0u] = bitcast<f32>(pack2x16float(vec2<f32>(loP.x, loP.y)));
        h_prim[ho + 1u] = bitcast<f32>(pack2x16float(vec2<f32>(loP.z, hiP.x)));
        h_prim[ho + 2u] = bitcast<f32>(pack2x16float(vec2<f32>(hiP.y, hiP.z)));
        h_prim[ho + 3u] = bitcast<f32>(rPack);

        let so = h_u.offSortedF + dst * 12u;
        h_prim[so + 0u]  = p0.x; h_prim[so + 1u]  = p0.y; h_prim[so + 2u]  = p0.z;
        h_prim[so + 3u]  = p1.x; h_prim[so + 4u]  = p1.y; h_prim[so + 5u]  = p1.z;
        h_prim[so + 6u]  = p2.x; h_prim[so + 7u]  = p2.y; h_prim[so + 8u]  = p2.z;
        h_prim[so + 9u]  = bitcast<f32>(v0 | (v1 << 16u));
        h_prim[so + 10u] = bitcast<f32>(v2);
        h_prim[so + 11u] = bitcast<f32>(f);
    } else {
        let e = (wgid.x - wgF) * 64u + lid;
        if (e >= h_u.E) { return; }
        let uo = h_u.offUnsortedE + e * 10u;
        let key = bitcast<u32>(h_prim[uo + 9u]);
        let dst = atomicAdd(&h_hash[H_E_CURSORS + key], 1u);
        let eo = h_u.offEdges + e * 2u;
        let v0 = h_filt[eo]; let v1 = h_filt[eo + 1u];
        let p0 = ldV3_ro(&h_x, v0); let p1 = ldV3_ro(&h_x, v1);
        let lo = vec3<f32>(h_prim[uo + 3u], h_prim[uo + 4u], h_prim[uo + 5u]);
        let hi = vec3<f32>(h_prim[uo + 6u], h_prim[uo + 7u], h_prim[uo + 8u]);
        let loP = lo - max(abs(lo) * 0.002, vec3<f32>(1.0e-4));
        let hiP = hi + max(abs(hi) * 0.002, vec3<f32>(1.0e-4));
        let rOutE = max(h_ref[rOutBase + v0], h_ref[rOutBase + v1]);
        let rSubE = max(h_ref[rSubBase + v0], h_ref[rSubBase + v1]);
        let rPack = pack2x16float(vec2<f32>(rOutE * 1.002 + 1.0e-5, rSubE * 1.002 + 1.0e-5));
        let ho = offHotE + dst * 4u;
        h_prim[ho + 0u] = bitcast<f32>(pack2x16float(vec2<f32>(loP.x, loP.y)));
        h_prim[ho + 1u] = bitcast<f32>(pack2x16float(vec2<f32>(loP.z, hiP.x)));
        h_prim[ho + 2u] = bitcast<f32>(pack2x16float(vec2<f32>(hiP.y, hiP.z)));
        h_prim[ho + 3u] = bitcast<f32>(rPack);

        let so = h_u.offSortedE + dst * 8u;
        h_prim[so + 0u] = p0.x; h_prim[so + 1u] = p0.y; h_prim[so + 2u] = p0.z;
        h_prim[so + 3u] = p1.x; h_prim[so + 4u] = p1.y; h_prim[so + 5u] = p1.z;
        h_prim[so + 6u] = bitcast<f32>(v0 | (v1 << 16u));
        h_prim[so + 7u] = bitcast<f32>(e);
    }
}

// =========================================================================
// 3. Fused Spatial Hash Query (8 lanes/query, X-span, 16B hot f16 AABB, 7 storage bufs)
// =========================================================================

@group(0) @binding(0) var<uniform> q_u: BpUniforms;
@group(0) @binding(1) var<storage, read> q_x: array<f32>;
@group(0) @binding(2) var<storage, read> q_filt: array<u32>;
@group(0) @binding(3) var<storage, read> q_prim: array<f32>;
@group(0) @binding(4) var<storage, read> q_hash: array<u32>;
@group(0) @binding(5) var<storage, read_write> q_pairs: array<u32>;
@group(0) @binding(6) var<storage, read_write> q_meta: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> q_ref: array<f32>;

// Per-thread bank-conflict-free SRAM buffers (stride 64) to batch outer/grad/dat global atomics!
// outer pairs packed into 1 u32 (v|(fid<<16) or ea|(eb<<16)) -> 16 slots/thread fits in 4 KB!
var<workgroup> q_oBuf: array<u32, 1024>;     // 16 slots/thread (4 KB)
var<workgroup> q_gBuf: array<vec2<u32>, 256>; // 4 slots/thread (2 KB)
var<workgroup> q_dBuf: array<vec2<u32>, 256>; // 4 slots/thread (2 KB)

fn q_flushOuter(lid: u32, n: u32, mSlot: u32, baseOff: u32, cap: u32) {
    if (n == 0u) { return; }
    let dst = atomicAdd(&q_meta[mSlot], n);
    let lim = select(0u, min(n, cap - dst), dst < cap);
    for (var k = 0u; k < lim; k = k + 1u) {
        q_pairs[baseOff + dst + k] = q_oBuf[k * 64u + lid];
    }
}

fn q_flushGrad(lid: u32, n: u32, mSlot: u32, baseOff: u32, cap: u32) {
    if (n == 0u) { return; }
    let dst = atomicAdd(&q_meta[mSlot], n);
    let lim = select(0u, min(n, cap - dst), dst < cap);
    for (var k = 0u; k < lim; k = k + 1u) {
        let p = q_gBuf[k * 64u + lid];
        let o = baseOff + (dst + k) * 2u;
        q_pairs[o] = p.x;
        q_pairs[o + 1u] = p.y;
    }
}

fn q_flushDat(lid: u32, n: u32, mSlot: u32, baseOff: u32, cap: u32) {
    if (n == 0u) { return; }
    let dst = atomicAdd(&q_meta[mSlot], n);
    let lim = select(0u, min(n, cap - dst), dst < cap);
    for (var k = 0u; k < lim; k = k + 1u) {
        let p = q_dBuf[k * 64u + lid];
        let o = baseOff + (dst + k) * 2u;
        q_pairs[o] = p.x;
        q_pairs[o + 1u] = p.y;
    }
}

@compute @workgroup_size(64)
fn bp_hash_query_vtee(
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>
) {
    let lid = lid_v.x;
    let lane = lid & 7u;
    let sub = lid >> 3u;
    let wgSVq = (q_u.surfV + 7u) >> 3u;
    let cRad = q_u.clothRadius;
    let cPad = cRad + 1.0e-4;
    let maxOutPad = o2f(atomicLoad(&q_meta[M_MAX_OUTER_R])) * 1.003 + 2.0e-4;
    let offHotF = q_u.offUnsortedE + q_u.E * 10u;
    let offHotE = offHotF + q_u.F * 4u;

    if (wgid.x < wgSVq) {
        let idx = wgid.x * 8u + sub;
        if (idx >= q_u.surfV) { return; }
        let v = q_filt[q_u.offSurfVerts + idx];
        let pv = ldV3_ro(&q_x, v);
        let rSubV = q_ref[12u * q_u.V + v] + 1.0e-4;
        let rOutV = q_ref[13u * q_u.V + v] + cPad;
        let filtLo = q_filt[q_u.offVtFiltOff + v];
        let filtHi = q_filt[q_u.offVtFiltOff + v + 1u];
        let hasFilt = filtLo < filtHi;

        let invCell = bitcast<f32>(atomicLoad(&q_meta[M_INV_CELL_F]));
        let extF = vec3<f32>(
            bitcast<f32>(atomicLoad(&q_meta[M_MAX_EXT_F_X])),
            bitcast<f32>(atomicLoad(&q_meta[M_MAX_EXT_F_Y])),
            bitcast<f32>(atomicLoad(&q_meta[M_MAX_EXT_F_Z])),
        );
        let reach = 0.5 * extF + vec3<f32>(rOutV + maxOutPad);
        let minCx = max(i32(floor((pv.x - reach.x) * invCell)), bitcast<i32>(atomicLoad(&q_meta[M_CELL_F_MIN_X])));
        let maxCx = min(i32(floor((pv.x + reach.x) * invCell)), bitcast<i32>(atomicLoad(&q_meta[M_CELL_F_MAX_X])));
        let minCy = max(i32(floor((pv.y - reach.y) * invCell)), bitcast<i32>(atomicLoad(&q_meta[M_CELL_F_MIN_Y])));
        let maxCy = min(i32(floor((pv.y + reach.y) * invCell)), bitcast<i32>(atomicLoad(&q_meta[M_CELL_F_MAX_Y])));
        let minCz = max(i32(floor((pv.z - reach.z) * invCell)), bitcast<i32>(atomicLoad(&q_meta[M_CELL_F_MIN_Z])));
        let maxCz = min(i32(floor((pv.z + reach.z) * invCell)), bitcast<i32>(atomicLoad(&q_meta[M_CELL_F_MAX_Z])));
        if (minCx > maxCx || minCy > maxCy || minCz > maxCz) { return; }

        let x0 = minCx & HASH_X_MASK;
        let x1 = maxCx & HASH_X_MASK;
        let nsp = select(2, 1, x0 <= x1);
        let capO = q_u.maxOuterVt;
        let capS = q_u.maxSubVt;
        var nO = 0u;
        var nG = 0u;
        var nD = 0u;

        for (var qz = minCz; qz <= maxCz; qz = qz + 1) {
            let zbase = u32(qz & HASH_Z_MASK) << 9u;
            for (var qy = minCy; qy <= maxCy; qy = qy + 1) {
                let yzbase = zbase | (u32(qy & HASH_Y_MASK) << 5u);
                for (var sp = 0; sp < nsp; sp = sp + 1) {
                    let lo = q_hash[H_F_OFFSETS + yzbase + u32(select(0, x0, sp == 0))];
                    let hi = q_hash[H_F_OFFSETS + yzbase + u32(select(x1 + 1, select(32, x1 + 1, x0 <= x1), sp == 0))];
                    for (var row = lo + lane; row < hi; row = row + 8u) {
                        let ho = offHotF + row * 4u;
                        let h0 = unpack2x16float(bitcast<u32>(q_prim[ho + 0u]));
                        let h1 = unpack2x16float(bitcast<u32>(q_prim[ho + 1u]));
                        let h2 = unpack2x16float(bitcast<u32>(q_prim[ho + 2u]));
                        let rF = unpack2x16float(bitcast<u32>(q_prim[ho + 3u]));
                        let rPair = rOutV + rF.x;
                        let r2 = rPair * rPair;
                        let r2a = (rPair + 1.0e-5) * (rPair + 1.0e-5);
                        let flo = vec3<f32>(h0.x, h0.y, h1.x);
                        let fhi = vec3<f32>(h1.y, h2.x, h2.y);
                        if (aabbPointDistSq(flo, fhi, pv) >= r2a) { continue; }
                        let so = q_u.offSortedF + row * 12u;
                        let v01 = bitcast<u32>(q_prim[so + 9u]);
                        let fv0 = v01 & 0xFFFFu;
                        let fv1 = v01 >> 16u;
                        let fv2 = bitcast<u32>(q_prim[so + 10u]);
                        if (v == fv0 || v == fv1 || v == fv2) { continue; }
                        let fid = bitcast<u32>(q_prim[so + 11u]);
                        if (hasFilt && csrContains(&q_filt, q_u.offVtFiltOff, q_u.offVtFiltTgt, v, fid)) { continue; }
                        let a = vec3<f32>(q_prim[so + 0u], q_prim[so + 1u], q_prim[so + 2u]);
                        let b = vec3<f32>(q_prim[so + 3u], q_prim[so + 4u], q_prim[so + 5u]);
                        let c = vec3<f32>(q_prim[so + 6u], q_prim[so + 7u], q_prim[so + 8u]);
                        let d2 = triDistSq(pv, a, b, c);
                        if (d2 < r2) {
                            q_oBuf[nO * 64u + lid] = v | (fid << 16u);
                            nO += 1u;
                            if (nO == 16u) { q_flushOuter(lid, 16u, M_OUTER_VT, 0u, capO); nO = 0u; }
                            let mDat = rSubV + rF.y;
                            let mGrad = mDat + cRad;
                            if (d2 <= mGrad * mGrad) {
                                let pk = vec2<u32>(v | (fv0 << 16u), fv1 | (fv2 << 16u));
                                q_gBuf[nG * 64u + lid] = pk;
                                nG += 1u;
                                if (nG == 4u) { q_flushGrad(lid, 4u, M_GRAD_VT, q_u.offGradVt, capS); nG = 0u; }
                                if (d2 <= mDat * mDat) {
                                    q_dBuf[nD * 64u + lid] = pk;
                                    nD += 1u;
                                    if (nD == 4u) { q_flushDat(lid, 4u, M_DAT_VT, q_u.offDatVt, capS); nD = 0u; }
                                }
                            }
                        }
                    }
                }
            }
        }
        q_flushOuter(lid, nO, M_OUTER_VT, 0u, capO);
        q_flushGrad(lid, nG, M_GRAD_VT, q_u.offGradVt, capS);
        q_flushDat(lid, nD, M_DAT_VT, q_u.offDatVt, capS);
    } else {
        let row = (wgid.x - wgSVq) * 8u + sub;
        if (row >= q_u.E) { return; }
        let hoA = offHotE + row * 4u;
        let ah0 = unpack2x16float(bitcast<u32>(q_prim[hoA + 0u]));
        let ah1 = unpack2x16float(bitcast<u32>(q_prim[hoA + 1u]));
        let ah2 = unpack2x16float(bitcast<u32>(q_prim[hoA + 2u]));
        let rA  = unpack2x16float(bitcast<u32>(q_prim[hoA + 3u]));
        let alo = vec3<f32>(ah0.x, ah0.y, ah1.x);
        let ahi = vec3<f32>(ah1.y, ah2.x, ah2.y);
        let soA = q_u.offSortedE + row * 8u;
        let pa0 = vec3<f32>(q_prim[soA + 0u], q_prim[soA + 1u], q_prim[soA + 2u]);
        let pa1 = vec3<f32>(q_prim[soA + 3u], q_prim[soA + 4u], q_prim[soA + 5u]);
        let a01 = bitcast<u32>(q_prim[soA + 6u]);
        let a0 = a01 & 0xFFFFu;
        let a1 = a01 >> 16u;
        let src = bitcast<u32>(q_prim[soA + 7u]);
        let rOutA = rA.x + cPad;
        let rSubA = rA.y + 1.0e-4;
        let hasEeFilt = q_filt[q_u.offEeFiltOff + q_u.E] != 0u;

        let invCell = bitcast<f32>(atomicLoad(&q_meta[M_INV_CELL_E]));
        let extE = vec3<f32>(
            bitcast<f32>(atomicLoad(&q_meta[M_MAX_EXT_E_X])),
            bitcast<f32>(atomicLoad(&q_meta[M_MAX_EXT_E_Y])),
            bitcast<f32>(atomicLoad(&q_meta[M_MAX_EXT_E_Z])),
        );
        let pad = 0.5 * extE + vec3<f32>(rOutA + maxOutPad);
        let minCx = max(i32(floor((alo.x - pad.x) * invCell)), bitcast<i32>(atomicLoad(&q_meta[M_CELL_E_MIN_X])));
        let maxCx = min(i32(floor((ahi.x + pad.x) * invCell)), bitcast<i32>(atomicLoad(&q_meta[M_CELL_E_MAX_X])));
        let minCy = max(i32(floor((alo.y - pad.y) * invCell)), bitcast<i32>(atomicLoad(&q_meta[M_CELL_E_MIN_Y])));
        let maxCy = min(i32(floor((ahi.y + pad.y) * invCell)), bitcast<i32>(atomicLoad(&q_meta[M_CELL_E_MAX_Y])));
        let minCz = max(i32(floor((alo.z - pad.z) * invCell)), bitcast<i32>(atomicLoad(&q_meta[M_CELL_E_MIN_Z])));
        let maxCz = min(i32(floor((ahi.z + pad.z) * invCell)), bitcast<i32>(atomicLoad(&q_meta[M_CELL_E_MAX_Z])));
        if (minCx > maxCx || minCy > maxCy || minCz > maxCz) { return; }

        let x0 = minCx & HASH_X_MASK;
        let x1 = maxCx & HASH_X_MASK;
        let nsp = select(2, 1, x0 <= x1);
        let capO = q_u.maxOuterEe;
        let capS = q_u.maxSubEe;
        let eeBase = q_u.offOuterEe;
        var nO = 0u;
        var nG = 0u;
        var nD = 0u;

        for (var qz = minCz; qz <= maxCz; qz = qz + 1) {
            let zbase = u32(qz & HASH_Z_MASK) << 9u;
            for (var qy = minCy; qy <= maxCy; qy = qy + 1) {
                let yzbase = zbase | (u32(qy & HASH_Y_MASK) << 5u);
                for (var sp = 0; sp < nsp; sp = sp + 1) {
                    var lo = q_hash[H_E_OFFSETS + yzbase + u32(select(0, x0, sp == 0))];
                    let hi = q_hash[H_E_OFFSETS + yzbase + u32(select(x1 + 1, select(32, x1 + 1, x0 <= x1), sp == 0))];
                    if (hi <= row + 1u) { continue; }
                    if (lo <= row) { lo = row + 1u; }
                    for (var rowB = lo + lane; rowB < hi; rowB = rowB + 8u) {
                        let hoB = offHotE + rowB * 4u;
                        let bh0 = unpack2x16float(bitcast<u32>(q_prim[hoB + 0u]));
                        let bh1 = unpack2x16float(bitcast<u32>(q_prim[hoB + 1u]));
                        let bh2 = unpack2x16float(bitcast<u32>(q_prim[hoB + 2u]));
                        let rB  = unpack2x16float(bitcast<u32>(q_prim[hoB + 3u]));
                        let rPair = rOutA + rB.x;
                        let r2 = rPair * rPair;
                        let r2a = (rPair + 1.0e-5) * (rPair + 1.0e-5);
                        let blo = vec3<f32>(bh0.x, bh0.y, bh1.x);
                        let bhi = vec3<f32>(bh1.y, bh2.x, bh2.y);
                        if (aabbBoxDistSq(alo, ahi, blo, bhi) >= r2a) { continue; }
                        let soB = q_u.offSortedE + rowB * 8u;
                        let b01 = bitcast<u32>(q_prim[soB + 6u]);
                        let b0 = b01 & 0xFFFFu;
                        let b1 = b01 >> 16u;
                        if (a0 == b0 || a0 == b1 || a1 == b0 || a1 == b1) { continue; }
                        let eb = bitcast<u32>(q_prim[soB + 7u]);
                        let eaMin = min(src, eb);
                        let ebMax = max(src, eb);
                        if (hasEeFilt && csrContains(&q_filt, q_u.offEeFiltOff, q_u.offEeFiltTgt, eaMin, ebMax)) { continue; }
                        let pb0 = vec3<f32>(q_prim[soB + 0u], q_prim[soB + 1u], q_prim[soB + 2u]);
                        let pb1 = vec3<f32>(q_prim[soB + 3u], q_prim[soB + 4u], q_prim[soB + 5u]);
                        let d2 = segDistSq(pa0, pa1, pb0, pb1, q_u.edgeEps);
                        if (d2 < r2) {
                            q_oBuf[nO * 64u + lid] = eaMin | (ebMax << 16u);
                            nO += 1u;
                            if (nO == 16u) { q_flushOuter(lid, 16u, M_OUTER_EE, eeBase, capO); nO = 0u; }
                            let mDat = rSubA + rB.y;
                            let mGrad = mDat + cRad;
                            if (d2 <= mGrad * mGrad) {
                                let pk = vec2<u32>(a01, b01);
                                q_gBuf[nG * 64u + lid] = pk;
                                nG += 1u;
                                if (nG == 4u) { q_flushGrad(lid, 4u, M_GRAD_EE, q_u.offGradEe, capS); nG = 0u; }
                                if (d2 <= mDat * mDat) {
                                    q_dBuf[nD * 64u + lid] = pk;
                                    nD += 1u;
                                    if (nD == 4u) { q_flushDat(lid, 4u, M_DAT_EE, q_u.offDatEe, capS); nD = 0u; }
                                }
                            }
                        }
                    }
                }
            }
        }
        q_flushOuter(lid, nO, M_OUTER_EE, eeBase, capO);
        q_flushGrad(lid, nG, M_GRAD_EE, q_u.offGradEe, capS);
        q_flushDat(lid, nD, M_DAT_EE, q_u.offDatEe, capS);
    }
}

// =========================================================================
// 4. Two-Level Narrowband Compaction (<= 6 storage buffers)
// =========================================================================

@group(0) @binding(0) var<uniform> nb_u: BpUniforms;
@group(0) @binding(1) var<storage, read> nb_pos: array<f32>;
@group(0) @binding(2) var<storage, read> nb_cand: array<f32>;
@group(0) @binding(3) var<storage, read> nb_filt: array<u32>;
@group(0) @binding(4) var<storage, read_write> nb_ref: array<f32>;
@group(0) @binding(5) var<storage, read_write> nb_prim: array<f32>;
@group(0) @binding(6) var<storage, read_write> nb_meta: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> nb_stepAux: array<f32>;

// Build per-vertex subRef + adaptive r_v[i] after predictor commit
@compute @workgroup_size(64)
fn bp_nb_prep_build(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let V = nb_u.V;
    if (i >= V) { return; }
    let rBase = V * 12u; // 4 * 3V floats
    let rOut = nb_ref[V * 13u + i];
    let cp = ldV3_ro(&nb_cand, i);
    let pp = ldV3_ro(&nb_pos, i);
    let dOff = 5u * V + i * 12u + 3u;
    let inrt = vec3<f32>(nb_stepAux[dOff], nb_stepAux[dOff + 1u], nb_stepAux[dOff + 2u]);
    let usePrev = atomicLoad(&nb_meta[M_HAS_PREV]) != 0u;
    let predMove = length(cp - pp);
    let velMove = length(inrt - pp);
    let optMove = select(0.0, length(pp - ldV3_rw(&nb_ref, 3u * V + i)), usePrev);
    stV3(&nb_ref, 2u * V + i, cp); // subRef
    stV3(&nb_ref, 3u * V + i, cp); // prevPostPred
    nb_ref[rBase + i] = computeSubRadiusBuild(predMove, optMove, velMove, rOut);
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
    let rOut = nb_ref[V * 13u + i];
    let cp = ldV3_ro(&nb_cand, i);
    let moved = length(cp - ldV3_rw(&nb_ref, 2u * V + i));
    let r = computeSubRadiusExpand(moved, nb_ref[rBase + i], rOut);
    stV3(&nb_ref, 2u * V + i, cp);
    nb_ref[rBase + i] = r;
}

// Build face & edge narrowband 16B f16 AABBs + radii in ONE dispatch!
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
        let loP = lo - max(abs(lo) * 0.002, vec3<f32>(1.0e-4));
        let hiP = hi + max(abs(hi) * 0.002, vec3<f32>(1.0e-4));
        let fr = max(nb_ref[rBase + a], max(nb_ref[rBase + b], nb_ref[rBase + c]));
        let o = nb_u.offNbF + f * 4u;
        nb_prim[o + 0u] = bitcast<f32>(pack2x16float(vec2<f32>(loP.x, loP.y)));
        nb_prim[o + 1u] = bitcast<f32>(pack2x16float(vec2<f32>(loP.z, hiP.x)));
        nb_prim[o + 2u] = bitcast<f32>(pack2x16float(vec2<f32>(hiP.y, hiP.z)));
        nb_prim[o + 3u] = fr;
    } else {
        let e = (wgid.x - wgF) * 64u + lid;
        if (e >= nb_u.E) { return; }
        let eo = nb_u.offEdges + e * 2u;
        let a = nb_filt[eo]; let b = nb_filt[eo + 1u];
        let pa = ldV3_rw(&nb_ref, 2u * V + a);
        let pb = ldV3_rw(&nb_ref, 2u * V + b);
        let lo = min(pa, pb);
        let hi = max(pa, pb);
        let loP = lo - max(abs(lo) * 0.002, vec3<f32>(1.0e-4));
        let hiP = hi + max(abs(hi) * 0.002, vec3<f32>(1.0e-4));
        let er = max(nb_ref[rBase + a], nb_ref[rBase + b]);
        let o = nb_u.offNbE + e * 4u;
        nb_prim[o + 0u] = bitcast<f32>(pack2x16float(vec2<f32>(loP.x, loP.y)));
        nb_prim[o + 1u] = bitcast<f32>(pack2x16float(vec2<f32>(loP.z, hiP.x)));
        nb_prim[o + 2u] = bitcast<f32>(pack2x16float(vec2<f32>(hiP.y, hiP.z)));
        nb_prim[o + 3u] = er;
    }
}

// Fused narrowband compaction with workgroup-scanned batched atomics (VT + EE in ONE dispatch!)
@group(0) @binding(0) var<uniform> cp_u: BpUniforms;
@group(0) @binding(1) var<storage, read> cp_filt: array<u32>;
@group(0) @binding(2) var<storage, read> cp_ref: array<f32>;
@group(0) @binding(3) var<storage, read> cp_prim: array<f32>;
@group(0) @binding(4) var<storage, read_write> cp_pairs: array<u32>;
@group(0) @binding(5) var<storage, read_write> cp_meta: array<atomic<u32>>;

var<workgroup> cp_scan: array<u32, 128>;
var<workgroup> cp_u0: u32;
var<workgroup> cp_u1: u32;
var<workgroup> cp_baseG: u32;
var<workgroup> cp_baseD: u32;

// @SUBGROUP_FALLBACK_START
fn cp_scan_alloc(lid: u32, _sgLane: u32, _sgSize: u32, packed: u32, mGrad: u32, mDat: u32) -> u32 {
    cp_scan[lid] = packed;
    workgroupBarrier();
    for (var off = 1u; off < 128u; off <<= 1u) {
        let val = select(0u, cp_scan[lid - off], lid >= off);
        workgroupBarrier();
        cp_scan[lid] += val;
        workgroupBarrier();
    }
    let inc = cp_scan[lid];
    if (lid == 127u) {
        let totG = inc & 0xFFFFu;
        let totD = inc >> 16u;
        cp_baseG = select(0u, atomicAdd(&cp_meta[mGrad], totG), totG > 0u);
        cp_baseD = select(0u, atomicAdd(&cp_meta[mDat], totD), totD > 0u);
    }
    workgroupBarrier();
    return inc - packed;
}
// @SUBGROUP_VARIANT_START
/*
fn cp_scan_alloc(lid: u32, sgLane: u32, sgSize: u32, packed: u32, mGrad: u32, mDat: u32) -> u32 {
    let sgExc = subgroupExclusiveAdd(packed);
    let sgTot = subgroupAdd(packed);
    let sgIdx = lid / sgSize;
    if (sgLane == 0u) {
        cp_scan[sgIdx] = sgTot;
    }
    workgroupBarrier();
    if (lid == 0u) {
        var acc = 0u;
        let nSg = max(1u, 128u / sgSize);
        for (var s = 0u; s < nSg; s = s + 1u) {
            let t = cp_scan[s];
            cp_scan[s] = acc;
            acc += t;
        }
        let totG = acc & 0xFFFFu;
        let totD = acc >> 16u;
        cp_baseG = select(0u, atomicAdd(&cp_meta[mGrad], totG), totG > 0u);
        cp_baseD = select(0u, atomicAdd(&cp_meta[mDat], totD), totD > 0u);
    }
    workgroupBarrier();
    return cp_scan[sgIdx] + sgExc;
}
*/
// @SUBGROUP_END

@compute @workgroup_size(128)
fn bp_nb_compact_vtee(
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
    // @SUBGROUP_FALLBACK_START
    // @SUBGROUP_VARIANT_START
    /* @builtin(subgroup_invocation_id) sgLane: u32,
       @builtin(subgroup_size) sgSize: u32, */
    // @SUBGROUP_END
) {
    // @SUBGROUP_FALLBACK_START
    let sgLane = 0u; let sgSize = 128u;
    // @SUBGROUP_VARIANT_START
    /* */
    // @SUBGROUP_END
    let lid = lid_v.x;
    if (lid == 0u) {
        let wgVt = atomicLoad(&cp_meta[M_NB_WG_VT]);
        cp_u0 = wgVt;
        if (wgid.x < wgVt) {
            cp_u1 = atomicLoad(&cp_meta[M_OUTER_VT]);
        } else {
            cp_u1 = atomicLoad(&cp_meta[M_OUTER_EE]);
        }
    }
    let wgVt = workgroupUniformLoad(&cp_u0);
    let total = workgroupUniformLoad(&cp_u1);
    let V = cp_u.V;

    if (wgid.x < wgVt) {
        let stride = wgVt * 128u;
        let rBase = V * 12u;
        for (var baseK = wgid.x * 128u; baseK < total; baseK += stride) {
            let k = baseK + lid;
            var pk0 = 0u; var pk1 = 0u;
            var isGrad = 0u; var isDat = 0u;
            if (k < total) {
                let opk = cp_pairs[k];
                let v = opk & 0xFFFFu;
                let f = opk >> 16u;
                let pv = ldV3_ro(&cp_ref, 2u * V + v);
                let o = cp_u.offNbF + f * 4u;
                let h0 = unpack2x16float(bitcast<u32>(cp_prim[o + 0u]));
                let h1 = unpack2x16float(bitcast<u32>(cp_prim[o + 1u]));
                let h2 = unpack2x16float(bitcast<u32>(cp_prim[o + 2u]));
                let fr = cp_prim[o + 3u];
                let flo = vec3<f32>(h0.x, h0.y, h1.x);
                let fhi = vec3<f32>(h1.y, h2.x, h2.y);
                let mDat = cp_ref[rBase + v] + fr + 1.0e-4;
                let mGrad = mDat + cp_u.clothRadius;
                if (aabbPointDistSq(flo, fhi, pv) <= mGrad * mGrad) {
                    let fo = cp_u.offFaces + f * 3u;
                    let fv0 = cp_filt[fo];
                    let fv1 = cp_filt[fo + 1u];
                    let fv2 = cp_filt[fo + 2u];
                    let a = ldV3_ro(&cp_ref, 2u * V + fv0);
                    let b = ldV3_ro(&cp_ref, 2u * V + fv1);
                    let c = ldV3_ro(&cp_ref, 2u * V + fv2);
                    let d2 = triDistSq(pv, a, b, c);
                    if (d2 <= mGrad * mGrad) {
                        pk0 = v | (fv0 << 16u);
                        pk1 = fv1 | (fv2 << 16u);
                        isGrad = 1u;
                        if (d2 <= mDat * mDat) { isDat = 1u; }
                    }
                }
            }
            // Pack (isGrad, isDat) into one u32 and scan once per 128 pairs -> <=2 global atomics/WG
            let packed = isGrad | (isDat << 16u);
            let exc = cp_scan_alloc(lid, sgLane, sgSize, packed, M_GRAD_VT, M_DAT_VT);
            if (isGrad != 0u) {
                let dst = cp_baseG + (exc & 0xFFFFu);
                if (dst < cp_u.maxSubVt) {
                    cp_pairs[cp_u.offGradVt + dst * 2u] = pk0;
                    cp_pairs[cp_u.offGradVt + dst * 2u + 1u] = pk1;
                }
                if (isDat != 0u) {
                    let dd = cp_baseD + (exc >> 16u);
                    if (dd < cp_u.maxSubVt) {
                        cp_pairs[cp_u.offDatVt + dd * 2u] = pk0;
                        cp_pairs[cp_u.offDatVt + dd * 2u + 1u] = pk1;
                    }
                }
            }
            workgroupBarrier();
        }
    } else {
        if (lid == 0u) { cp_u0 = atomicLoad(&cp_meta[M_NB_WG_EE]); }
        let wgEe = workgroupUniformLoad(&cp_u0);
        let stride = wgEe * 128u;
        let eeBase = cp_u.offOuterEe;
        for (var baseK = (wgid.x - wgVt) * 128u; baseK < total; baseK += stride) {
            let k = baseK + lid;
            var pk0 = 0u; var pk1 = 0u;
            var isGrad = 0u; var isDat = 0u;
            if (k < total) {
                let opk = cp_pairs[eeBase + k];
                let ea = opk & 0xFFFFu;
                let eb = opk >> 16u;
                let oa = cp_u.offNbE + ea * 4u;
                let ob = cp_u.offNbE + eb * 4u;
                let ah0 = unpack2x16float(bitcast<u32>(cp_prim[oa + 0u]));
                let ah1 = unpack2x16float(bitcast<u32>(cp_prim[oa + 1u]));
                let ah2 = unpack2x16float(bitcast<u32>(cp_prim[oa + 2u]));
                let ar  = cp_prim[oa + 3u];
                let alo = vec3<f32>(ah0.x, ah0.y, ah1.x);
                let ahi = vec3<f32>(ah1.y, ah2.x, ah2.y);
                let bh0 = unpack2x16float(bitcast<u32>(cp_prim[ob + 0u]));
                let bh1 = unpack2x16float(bitcast<u32>(cp_prim[ob + 1u]));
                let bh2 = unpack2x16float(bitcast<u32>(cp_prim[ob + 2u]));
                let br  = cp_prim[ob + 3u];
                let blo = vec3<f32>(bh0.x, bh0.y, bh1.x);
                let bhi = vec3<f32>(bh1.y, bh2.x, bh2.y);
                let mDat = ar + br + 1.0e-4;
                let mGrad = mDat + cp_u.clothRadius;
                if (aabbBoxDistSq(alo, ahi, blo, bhi) <= mGrad * mGrad) {
                    let eao = cp_u.offEdges + ea * 2u;
                    let ebo = cp_u.offEdges + eb * 2u;
                    let ia0 = cp_filt[eao]; let ia1 = cp_filt[eao + 1u];
                    let ib0 = cp_filt[ebo]; let ib1 = cp_filt[ebo + 1u];
                    let a0 = ldV3_ro(&cp_ref, 2u * V + ia0);
                    let a1 = ldV3_ro(&cp_ref, 2u * V + ia1);
                    let b0 = ldV3_ro(&cp_ref, 2u * V + ib0);
                    let b1 = ldV3_ro(&cp_ref, 2u * V + ib1);
                    let d2 = segDistSq(a0, a1, b0, b1, cp_u.edgeEps);
                    if (d2 <= mGrad * mGrad) {
                        pk0 = ia0 | (ia1 << 16u);
                        pk1 = ib0 | (ib1 << 16u);
                        isGrad = 1u;
                        if (d2 <= mDat * mDat) { isDat = 1u; }
                    }
                }
            }
            let packed = isGrad | (isDat << 16u);
            let exc = cp_scan_alloc(lid, sgLane, sgSize, packed, M_GRAD_EE, M_DAT_EE);
            if (isGrad != 0u) {
                let dst = cp_baseG + (exc & 0xFFFFu);
                if (dst < cp_u.maxSubEe) {
                    cp_pairs[cp_u.offGradEe + dst * 2u] = pk0;
                    cp_pairs[cp_u.offGradEe + dst * 2u + 1u] = pk1;
                }
                if (isDat != 0u) {
                    let dd = cp_baseD + (exc >> 16u);
                    if (dd < cp_u.maxSubEe) {
                        cp_pairs[cp_u.offDatEe + dd * 2u] = pk0;
                        cp_pairs[cp_u.offDatEe + dd * 2u + 1u] = pk1;
                    }
                }
            }
            workgroupBarrier();
        }
    }
}

@group(0) @binding(0) var<uniform> fn_u: BpUniforms;
@group(0) @binding(1) var<storage, read_write> fn_meta: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> fn_ind: array<u32>;
@group(0) @binding(3) var<storage, read_write> fn_scalars: SimScalars;

// Direct 1-WG dispatch (early-returns when clean) so bpIndirect is never bound
// as both indirect and read_write storage in the same dispatch scope.
@compute @workgroup_size(1)
fn bp_nb_finalize() {
    if (atomicLoad(&fn_meta[M_NB_RAN]) == 0u) { return; }
    let outerRan = atomicLoad(&fn_meta[M_OUTER_RAN]) != 0u;
    var ovfNow = false;

    if (outerRan) {
        var ovt = atomicLoad(&fn_meta[M_OUTER_VT]);
        if (ovt > fn_u.maxOuterVt) {
            ovt = fn_u.maxOuterVt;
            atomicStore(&fn_meta[M_OUTER_VT], ovt);
            atomicStore(&fn_meta[M_VT_OVF], 1u);
            ovfNow = true;
        }
        var oee = atomicLoad(&fn_meta[M_OUTER_EE]);
        if (oee > fn_u.maxOuterEe) {
            oee = fn_u.maxOuterEe;
            atomicStore(&fn_meta[M_OUTER_EE], oee);
            atomicStore(&fn_meta[M_EE_OVF], 1u);
            ovfNow = true;
        }
        atomicStore(&fn_meta[M_OUTER_RAN], 0u);
    }

    var gvt = atomicLoad(&fn_meta[M_GRAD_VT]);
    var gee = atomicLoad(&fn_meta[M_GRAD_EE]);
    var dvt = atomicLoad(&fn_meta[M_DAT_VT]);
    var dee = atomicLoad(&fn_meta[M_DAT_EE]);
    if (gvt > fn_u.maxSubVt) { gvt = fn_u.maxSubVt; atomicStore(&fn_meta[M_VT_OVF], 1u); ovfNow = true; }
    if (gee > fn_u.maxSubEe) { gee = fn_u.maxSubEe; atomicStore(&fn_meta[M_EE_OVF], 1u); ovfNow = true; }
    if (dvt > fn_u.maxSubVt) { dvt = fn_u.maxSubVt; atomicStore(&fn_meta[M_VT_OVF], 1u); ovfNow = true; }
    if (dee > fn_u.maxSubEe) { dee = fn_u.maxSubEe; atomicStore(&fn_meta[M_EE_OVF], 1u); ovfNow = true; }

    atomicStore(&fn_meta[M_GRAD_VT], gvt);
    atomicStore(&fn_meta[M_GRAD_EE], gee);
    atomicStore(&fn_meta[M_DAT_VT],  dvt);
    atomicStore(&fn_meta[M_DAT_EE],  dee);
    atomicStore(&fn_meta[M_NB_RAN], 0u);

    if (ovfNow) {
        // Dropped pairs make ball budgets unsafe: zero motion until a clean outer rebuild fits.
        atomicStore(&fn_meta[M_OVF_STEP], 1u);
        atomicStore(&fn_meta[M_OUTER_VALID], 0u);
        atomicStore(&fn_meta[M_NB_VALID], 0u);
        atomicStore(&fn_meta[M_NEED_OUTER], 1u);
        atomicStore(&fn_meta[M_NEED_NB], 0u);
        let curCapBits = atomicLoad(&fn_meta[M_ADAPT_CAP]);
        let curCap = select(bitcast<f32>(curCapBits), fn_u.maxOuterR, curCapBits == 0u);
        let nextCap = max(curCap * 0.5, max(0.25 * fn_u.clothRadius, 0.0005));
        atomicStore(&fn_meta[M_ADAPT_CAP], bitcast<u32>(nextCap));
    } else {
        atomicStore(&fn_meta[M_OVF_STEP], 0u);
        if (outerRan) {
            atomicStore(&fn_meta[M_OUTER_VALID], 1u);
            atomicStore(&fn_meta[M_NEED_OUTER], 0u);
            let curCapBits = atomicLoad(&fn_meta[M_ADAPT_CAP]);
            if (curCapBits != 0u) {
                let recCap = min(fn_u.maxOuterR, bitcast<f32>(curCapBits) * 1.02);
                atomicStore(&fn_meta[M_ADAPT_CAP], select(bitcast<u32>(recCap), 0u, recCap >= fn_u.maxOuterR * 0.999));
            }
        }
        atomicStore(&fn_meta[M_NB_VALID], 1u);
        atomicStore(&fn_meta[M_NEED_NB], 0u);
        atomicStore(&fn_meta[M_HAS_PREV], 1u);
    }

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

    let predActive = !ovfNow && (atomicLoad(&fn_meta[M_PRED_ACTIVE]) != 0u);
    atomicStore(&fn_meta[M_PRED_ACTIVE], 0u);
    setIndirectSlot(&fn_ind, IND_PRED_V,   select(0u, fn_u.wgV, predActive));
    setIndirectSlot(&fn_ind, IND_PRED_DAT, select(0u, wgDatVt + wgDatEe, predActive));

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
@group(0) @binding(3) var<storage, read> dt_pairs: array<u32>;
@group(0) @binding(4) var<storage, read> dt_meta: array<u32>;
@group(0) @binding(5) var<storage, read_write> dt_frac: array<atomic<u32>>;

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
            let pk0 = dt_pairs[base + pair * 2u];
            let pk1 = dt_pairs[base + pair * 2u + 1u];
            let v0 = pk0 & 0xFFFFu; let v1 = pk0 >> 16u;
            let v2 = pk1 & 0xFFFFu; let v3 = pk1 >> 16u;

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
                    var cand = certifyVT(faceN, p, t0, t1, t2);
                    if (cand.ok && cand.gap > best.gap) { best = cand; }
                    cand = certifyVT(cross(faceN, t1 - t0), p, t0, t1, t2);
                    if (cand.ok && cand.gap > best.gap) { best = cand; }
                    cand = certifyVT(cross(faceN, t2 - t0), p, t0, t1, t2);
                    if (cand.ok && cand.gap > best.gap) { best = cand; }
                    cand = certifyVT(cross(faceN, t2 - t1), p, t0, t1, t2);
                    if (cand.ok && cand.gap > best.gap) { best = cand; }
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
            let pk0 = dt_pairs[base + pair * 2u];
            let pk1 = dt_pairs[base + pair * 2u + 1u];
            let ia0 = pk0 & 0xFFFFu; let ia1 = pk0 >> 16u;
            let ib0 = pk1 & 0xFFFFu; let ib1 = pk1 >> 16u;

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
                    var cand = certifyEE(featureCross(db, da), a0, a1, b0, b1);
                    if (cand.ok && cand.gap > best.gap) { best = cand; }
                    cand = certifyEE(a0 - closestOnSeg(a0, b0, b1), a0, a1, b0, b1);
                    if (cand.ok && cand.gap > best.gap) { best = cand; }
                    cand = certifyEE(a1 - closestOnSeg(a1, b0, b1), a0, a1, b0, b1);
                    if (cand.ok && cand.gap > best.gap) { best = cand; }
                    cand = certifyEE(closestOnSeg(b0, a0, a1) - b0, a0, a1, b0, b1);
                    if (cand.ok && cand.gap > best.gap) { best = cand; }
                    cand = certifyEE(closestOnSeg(b1, a0, a1) - b1, a0, a1, b0, b1);
                    if (cand.ok && cand.gap > best.gap) { best = cand; }
                    if (da2 > SMALL_LEN_EPS * SMALL_LEN_EPS) {
                        cand = certifyEE(axis0 - da * (dot(axis0, da) / da2), a0, a1, b0, b1);
                        if (cand.ok && cand.gap > best.gap) { best = cand; }
                    }
                    if (db2 > SMALL_LEN_EPS * SMALL_LEN_EPS) {
                        cand = certifyEE(axis0 - db * (dot(axis0, db) / db2), a0, a1, b0, b1);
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
// 6. DAT Commit & Two-Level Ball-Budget Check (5 storage bufs)
//    Plus Fused Last-Iteration Commit + FinishStep (6 storage bufs)
// =========================================================================

@group(0) @binding(0) var<uniform> cm_u: BpUniforms;
@group(0) @binding(1) var<storage, read_write> cm_cand: array<f32>;
@group(0) @binding(2) var<storage, read> cm_disp: array<f32>;
@group(0) @binding(3) var<storage, read_write> cm_frac: array<u32>;
@group(0) @binding(4) var<storage, read> cm_ref: array<f32>;
@group(0) @binding(5) var<storage, read_write> cm_meta: array<atomic<u32>>;

var<workgroup> cm_wgFlags: atomic<u32>;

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

// Exact CUDA dat_apply_kernel: applies planar frac, clamps by outerRef & subRef ball budgets,
// and coalesces M_NEED_OUTER / M_NEED_NB into at most one global store per workgroup.
@compute @workgroup_size(64)
fn bp_commit_and_check(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let lid = lid_v.x;
    if (lid == 0u) { atomicStore(&cm_wgFlags, 0u); }
    workgroupBarrier();

    let i = gid.x;
    let V = cm_u.V;
    let ovfStep = atomicLoad(&cm_meta[M_OVF_STEP]) != 0u;
    if (i < V) {
        let cur = ldV3_rw(&cm_cand, i);
        let fPlanar = bitcast<f32>(cm_frac[i]);
        let dir = ldV3_ro(&cm_disp, i) * fPlanar;

        let oref = ldV3_ro(&cm_ref, i);
        let sref = ldV3_ro(&cm_ref, 2u * V + i);
        let rSub = cm_ref[V * 12u + i];
        let rOut = cm_ref[V * 13u + i];

        let bo = select(ballBudget(cur, dir, oref, rOut), 0.0, ovfStep);
        let bi = select(ballBudget(cur, dir, sref, rSub), 0.0, ovfStep);
        let b = min(bo, bi);
        let nxt = cur + dir * b;
        stV3(&cm_cand, i, nxt);
        // Record ball-budget clamp factor for Pass 2 so DAT-stopped vertices (b == 1) are not re-pushed.
        cm_frac[i] = bitcast<u32>(b);

        let outLim = rOut * (1.0 - 1.0e-5);
        let subLim = rSub * (1.0 - 1.0e-5);
        let dOut = nxt - oref;
        let dSub = nxt - sref;
        if (ovfStep || bo < 1.0 || dot(dOut, dOut) >= outLim * outLim) {
            atomicOr(&cm_wgFlags, 1u);
        } else if (bi < 1.0 || dot(dSub, dSub) >= subLim * subLim) {
            atomicOr(&cm_wgFlags, 2u);
        }
        if (!ovfStep && b < 0.999) {
            let rem = dir * (1.0 - b);
            // Trigger conditional Pass 2 when > 1.0 mm of predictor motion was ball-clamped
            // (preserves momentum on fast drag / free-fall without firing on minor slow-motion grazes)
            if (dot(rem, rem) > 1.0e-6) {
                atomicOr(&cm_wgFlags, 4u);
            }
        }
    }

    workgroupBarrier();
    if (lid == 0u) {
        let f = atomicLoad(&cm_wgFlags);
        if ((f & 1u) != 0u) { atomicStore(&cm_meta[M_NEED_OUTER], 1u); }
        if ((f & 2u) != 0u) { atomicStore(&cm_meta[M_NEED_NB], 1u); }
        if ((f & 4u) != 0u) { atomicStore(&cm_meta[M_PRED_ACTIVE], 1u); }
    }
}

// Re-initializes remaining predictor displacement for conditional Pass 2 (0 workgroups when idle).
@group(0) @binding(0) var<uniform> pi_u: BpUniforms;
@group(0) @binding(1) var<storage, read> pi_cand: array<f32>;
@group(0) @binding(2) var<storage, read> pi_stepAux: array<f32>;
@group(0) @binding(3) var<storage, read_write> pi_disp: array<f32>;
@group(0) @binding(4) var<storage, read_write> pi_frac: array<u32>;

@compute @workgroup_size(64)
fn bp_pred_init_disp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let V = pi_u.V;
    if (i >= V) { return; }
    let prevB = bitcast<f32>(pi_frac[i]);
    pi_frac[i] = bitcast<u32>(1.0f);
    if (prevB >= 0.999) {
        stV3(&pi_disp, i, vec3<f32>(0.0));
        return;
    }
    let cur = ldV3_ro(&pi_cand, i);
    let o = 5u * V + i * 12u + 3u;
    let inert = vec3<f32>(pi_stepAux[o], pi_stepAux[o + 1u], pi_stepAux[o + 2u]);
    let tgt = inert - vec3<f32>(0.0, pi_u.gravDisp, 0.0);
    stV3(&pi_disp, i, tgt - cur);
}

@group(0) @binding(0) var<uniform> cf_u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> cf_pos: array<f32>;
@group(0) @binding(2) var<storage, read_write> cf_vel: array<f32>;
@group(0) @binding(3) var<storage, read> cf_cand: array<f32>;
@group(0) @binding(4) var<storage, read_write> cf_disp: array<f32>;
@group(0) @binding(5) var<storage, read> cf_frac: array<u32>;
@group(0) @binding(6) var<storage, read> cf_ref: array<f32>;
@group(0) @binding(7) var<storage, read> cf_meta: array<u32>;

// Fuses the last L-BFGS iteration's DAT commit with nedo.pFinishStep (vel + reversal damping + pos update).
@compute @workgroup_size(64)
fn bp_commit_and_finish(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let V = cf_u.vertexCount;
    if (i >= V) { return; }

    let cur = ldV3_ro(&cf_cand, i);
    let fPlanar = bitcast<f32>(cf_frac[i]);
    let dir = ldV3_rw(&cf_disp, i) * fPlanar;

    let oref = ldV3_ro(&cf_ref, i);
    let sref = ldV3_ro(&cf_ref, 2u * V + i);
    let rSub = cf_ref[V * 12u + i];
    let rOut = cf_ref[V * 13u + i];

    let ovfStep = cf_meta[M_OVF_STEP] != 0u;
    let bo = select(ballBudget(cur, dir, oref, rOut), 0.0, ovfStep);
    let bi = select(ballBudget(cur, dir, sref, rSub), 0.0, ovfStep);
    let newX = cur + dir * min(bo, bi);

    let oldX = ldV3_rw(&cf_pos, i);
    let prevV = ldV3_rw(&cf_vel, i);
    var newV = (newX - oldX) / cf_u.dt;

    if (cf_u.relDamping > 0.0) {
        let newSq = dot(newV, newV);
        let prevSq = dot(prevV, prevV);
        if (newSq > 1.0e-12 && prevSq > 1.0e-12) {
            let cosAngle = dot(newV, prevV) * inverseSqrt(newSq * prevSq);
            let rev = max(0.0, -cosAngle);
            newV *= 1.0 - min(0.45, cf_u.relDamping * 2.5) * rev;
        }
    }

    stV3(&cf_vel, i, newV);
    if (cf_u.relDamping > 0.0 || cf_u.sleepSpeed > 0.0) {
        // nedo.pDampVelocity reads rawVel from displacementBuf
        stV3(&cf_disp, i, newV);
    }
    stV3(&cf_pos, i, newX);
}
