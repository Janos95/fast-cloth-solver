// =========================================================================
// Pure-WGSL Compact Block-Diagonal Preconditioned L-BFGS (CB-LBFGS, M = 6)
// WebGPU backend for fast-cloth-solver:
//   - 100% FP32, portable workgroup reductions (no optional subgroups)
//   - Zero elastic atomics (per-vertex CSR gather for tet volumetric SPD)
//   - Strictly <= 8 storage buffers per stage & <= 1 KB workgroup memory
//     (compliant with minimum WebGPU spec across Chrome, Safari, Firefox, Dawn)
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

struct LbfgsParams {
    nBlocks: u32,
    alpha0: f32,
    clearThresh: f32,
    gammaMax: f32,
    maxVertDisp: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

// Packed lbfgsState (array<u32>, 128 entries):
//   [0..15]  : si (i32)  — si[0]=iter_in_step, si[1]=cnt, si[2..7]=ring order, si[8]=write_slot
//   [16..79] : sf (f32)  — sf[0]=step_scale, sf[1..36]=S^T Y matrix (6x6)
//   [80..95] : coeffs(f32)— [0..5]=cs, [6..11]=cy, [12]=gamma, [13]=neg_scale, [14]=gPg
const ST_SI: u32 = 0u;
const ST_SF: u32 = 16u;
const ST_COEFFS: u32 = 80u;

// Packed lbfgsVecs (array<f32>, 14 * V * 3 floats):
//   slot 0      : x_prev  (offset 0 * V)
//   slot 1      : g_prev  (offset 1 * V)
//   slots 2..7  : s_buf[0..5] (offset (2 + k) * V)
//   slots 8..13 : y_buf[0..5] (offset (8 + k) * V)
const VEC_XPREV: u32 = 0u;
const VEC_GPREV: u32 = 1u;
const VEC_SBASE: u32 = 2u;
const VEC_YBASE: u32 = 8u;

struct Sym3 {
    h00: f32, h11: f32, h22: f32,
    h01: f32, h02: f32, h12: f32,
};

fn ld_sym3(hdiag: ptr<storage, array<f32>, read>, idx: u32) -> Sym3 {
    let o = idx * 6u;
    return Sym3(hdiag[o], hdiag[o + 1u], hdiag[o + 2u],
                hdiag[o + 3u], hdiag[o + 4u], hdiag[o + 5u]);
}

fn mul_sym3(m: Sym3, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        m.h00 * v.x + m.h01 * v.y + m.h02 * v.z,
        m.h01 * v.x + m.h11 * v.y + m.h12 * v.z,
        m.h02 * v.x + m.h12 * v.y + m.h22 * v.z,
    );
}

fn inv_sym3(m: Sym3) -> Sym3 {
    let c00 = m.h11 * m.h22 - m.h12 * m.h12;
    let c01 = m.h02 * m.h12 - m.h01 * m.h22;
    let c02 = m.h01 * m.h12 - m.h02 * m.h11;
    let c11 = m.h00 * m.h22 - m.h02 * m.h02;
    let c12 = m.h01 * m.h02 - m.h00 * m.h12;
    let c22 = m.h00 * m.h11 - m.h01 * m.h01;
    let det = m.h00 * c00 + m.h01 * c01 + m.h02 * c02;
    let tr = max(m.h00 + m.h11 + m.h22, 1.0e-12);
    if (det > 1.0e-18 * tr * tr * tr) {
        let invd = 1.0 / det;
        return Sym3(c00 * invd, c11 * invd, c22 * invd,
                    c01 * invd, c02 * invd, c12 * invd);
    }
    return Sym3(
        1.0 / max(m.h00, 1.0e-12),
        1.0 / max(m.h11, 1.0e-12),
        1.0 / max(m.h22, 1.0e-12),
        0.0, 0.0, 0.0,
    );
}

fn upper_tri_idx(a: u32, b: u32) -> u32 {
    let lo = min(a, b);
    let hi = max(a, b);
    return 37u + lo * 6u - (lo * (lo - 1u)) / 2u + (hi - lo);
}

// =========================================================================
// 1. Reset L-BFGS state at start of each substep (1 storage buffer)
// =========================================================================

@group(0) @binding(0) var<storage, read_write> r_state: array<u32>;

@compute @workgroup_size(1)
fn cblbfgs_reset_step() {
    r_state[ST_SI + 0u] = bitcast<u32>(0i);
    r_state[ST_SI + 1u] = bitcast<u32>(0i);
    r_state[ST_SI + 8u] = bitcast<u32>(-1i);
    r_state[ST_SF + 0u] = bitcast<u32>(1.0f);
}

// =========================================================================
// 2. Per-Tet Volumetric Rank-1 SPD Vectors (5 storage buffers, zero atomics!)
// =========================================================================

@group(0) @binding(0) var<uniform> th_u: SimUniforms;
@group(0) @binding(1) var<storage, read> th_x: array<f32>;
@group(0) @binding(2) var<storage, read> th_tets: array<u32>;
@group(0) @binding(3) var<storage, read> th_dmInv: array<f32>;
@group(0) @binding(4) var<storage, read> th_tetVol: array<f32>;
@group(0) @binding(5) var<storage, read_write> th_cornerVolVec: array<f32>;

fn th_readV3(idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(th_x[o], th_x[o + 1u], th_x[o + 2u]);
}

@compute @workgroup_size(64)
fn cblbfgs_tet_hdiag(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    if (t >= th_u.tetCount) { return; }

    let to = t * 4u;
    let i = th_tets[to];
    let j = th_tets[to + 1u];
    let k = th_tets[to + 2u];
    let l = th_tets[to + 3u];

    let xi = th_readV3(i);
    let ds = mat3x3<f32>(th_readV3(j) - xi, th_readV3(k) - xi, th_readV3(l) - xi);

    let mo = t * 9u;
    let dm = mat3x3<f32>(
        vec3<f32>(th_dmInv[mo],      th_dmInv[mo + 1u], th_dmInv[mo + 2u]),
        vec3<f32>(th_dmInv[mo + 3u], th_dmInv[mo + 4u], th_dmInv[mo + 5u]),
        vec3<f32>(th_dmInv[mo + 6u], th_dmInv[mo + 7u], th_dmInv[mo + 8u]),
    );

    let f = ds * dm;
    let c0 = cross(f[1], f[2]);
    let c1 = cross(f[2], f[0]);
    let c2 = cross(f[0], f[1]);

    let scale = sqrt(max(th_tetVol[t] * th_u.lam, 0.0));
    let vj = (c0 * dm[0].x + c1 * dm[1].x + c2 * dm[2].x) * scale;
    let vk = (c0 * dm[0].y + c1 * dm[1].y + c2 * dm[2].y) * scale;
    let vl = (c0 * dm[0].z + c1 * dm[1].z + c2 * dm[2].z) * scale;
    let vi = -(vj + vk + vl);

    let co = t * 12u;
    th_cornerVolVec[co + 0u] = vi.x; th_cornerVolVec[co + 1u] = vi.y; th_cornerVolVec[co + 2u] = vi.z;
    th_cornerVolVec[co + 3u] = vj.x; th_cornerVolVec[co + 4u] = vj.y; th_cornerVolVec[co + 5u] = vj.z;
    th_cornerVolVec[co + 6u] = vk.x; th_cornerVolVec[co + 7u] = vk.y; th_cornerVolVec[co + 8u] = vk.z;
    th_cornerVolVec[co + 9u] = vl.x; th_cornerVolVec[co + 10u] = vl.y; th_cornerVolVec[co + 11u] = vl.z;
}

// =========================================================================
// 3. Per-Vertex Gather 3x3 Block-Diagonal Hessian (8 storage buffers, 0 atomics!)
//    vertexRestMassH: 5 floats/vert = [rest.x, rest.y, rest.z, mass, staticH]
// =========================================================================

@group(0) @binding(0) var<uniform> gh_u: SimUniforms;
@group(0) @binding(1) var<storage, read> gh_x: array<f32>;
@group(0) @binding(2) var<storage, read> gh_cur: array<f32>;
@group(0) @binding(3) var<storage, read> gh_bodyContact: array<f32>;
@group(0) @binding(4) var<storage, read> gh_restMassH: array<f32>;
@group(0) @binding(5) var<storage, read> gh_vRowPtr: array<u32>;
@group(0) @binding(6) var<storage, read> gh_vCorner: array<u32>;
@group(0) @binding(7) var<storage, read> gh_cornerVolVec: array<f32>;
@group(0) @binding(8) var<storage, read_write> gh_hdiag: array<atomic<u32>>;

@compute @workgroup_size(64)
fn cblbfgs_gather_hdiag(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= gh_u.vertexCount) { return; }

    let rmo = i * 5u;
    let iRest = vec3<f32>(gh_restMassH[rmo], gh_restMassH[rmo + 1u], gh_restMassH[rmo + 2u]);
    let m = gh_restMassH[rmo + 3u];
    let staticH = gh_restMassH[rmo + 4u];

    var iso = staticH + m * gh_u.invDt2;
    if (gh_u.massDamping > 0.0) {
        iso += m * gh_u.massDamping / gh_u.dt;
    }

    let o = i * 3u;
    let xi = vec3<f32>(gh_x[o], gh_x[o + 1u], gh_x[o + 2u]);
    let cur = vec3<f32>(gh_cur[o], gh_cur[o + 1u], gh_cur[o + 2u]);

    // Interactive pull spring isotropic stiffness
    if (gh_u.grabStiffness > 0.0 && gh_u.grabVertex < gh_u.vertexCount) {
        let go = gh_u.grabVertex * 5u;
        let gRest = vec3<f32>(gh_restMassH[go], gh_restMassH[go + 1u], gh_restMassH[go + 2u]);
        let rDiff = iRest - gRest;
        let r2 = dot(rDiff, rDiff);
        let sigma2 = gh_u.grabRadius * gh_u.grabRadius;
        if (r2 < 9.0 * sigma2) {
            iso += exp(-0.5 * r2 / sigma2) * gh_u.grabStiffness;
        }
    }

    var h00 = iso;
    var h11 = iso;
    var h22 = iso;
    var h01 = 0.0;
    var h02 = 0.0;
    var h12 = 0.0;

    let begin = gh_vRowPtr[i];
    let end = gh_vRowPtr[i + 1u];
    for (var idx = begin; idx < end; idx = idx + 1u) {
        let ec = gh_vCorner[idx] * 3u;
        let v = vec3<f32>(gh_cornerVolVec[ec], gh_cornerVolVec[ec + 1u], gh_cornerVolVec[ec + 2u]);
        h00 += v.x * v.x;
        h11 += v.y * v.y;
        h22 += v.z * v.z;
        h01 += v.x * v.y;
        h02 += v.x * v.z;
        h12 += v.y * v.z;
    }

    let bo = i * 6u;
    let bPt = vec3<f32>(gh_bodyContact[bo], gh_bodyContact[bo + 1u], gh_bodyContact[bo + 2u]);
    let bN = vec3<f32>(gh_bodyContact[bo + 3u], gh_bodyContact[bo + 4u], gh_bodyContact[bo + 5u]);
    let gap = dot(xi - bPt, bN);
    let pen = max(gh_u.bodyRadius - gap, 0.0);
    if (pen > 0.0) {
        let kn = 2.0 * gh_u.bodyStiffness * (pen / gh_u.bodyRadius);
        h00 += kn * bN.x * bN.x;
        h11 += kn * bN.y * bN.y;
        h22 += kn * bN.z * bN.z;
        h01 += kn * bN.x * bN.y;
        h02 += kn * bN.x * bN.z;
        h12 += kn * bN.y * bN.z;

        let load = gh_u.bodyStiffness * (pen / gh_u.bodyRadius) * pen;
        let muLoad = gh_u.bodyFriction * load;
        if (muLoad > 0.0) {
            let rel = xi - cur;
            let tang = rel - dot(rel, bN) * bN;
            let dist = length(tang);
            let eps = gh_u.frictionEps;
            let kf = select(muLoad / max(dist, 1.0e-9), (muLoad / eps) * (2.0 - dist / eps), dist < eps);
            h00 += kf * (1.0 - bN.x * bN.x);
            h11 += kf * (1.0 - bN.y * bN.y);
            h22 += kf * (1.0 - bN.z * bN.z);
            h01 -= kf * bN.x * bN.y;
            h02 -= kf * bN.x * bN.z;
            h12 -= kf * bN.y * bN.z;
        }
    }

    let ho = i * 6u;
    atomicStore(&gh_hdiag[ho + 0u], bitcast<u32>(h00));
    atomicStore(&gh_hdiag[ho + 1u], bitcast<u32>(h11));
    atomicStore(&gh_hdiag[ho + 2u], bitcast<u32>(h22));
    atomicStore(&gh_hdiag[ho + 3u], bitcast<u32>(h01));
    atomicStore(&gh_hdiag[ho + 4u], bitcast<u32>(h02));
    atomicStore(&gh_hdiag[ho + 5u], bitcast<u32>(h12));
}

// =========================================================================
// 3B. Sparse Self-Contact 3x3 Hessian (VT & EE, normal + friction, 7 storage buffers)
// =========================================================================

@group(0) @binding(0) var<uniform> ch_u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> ch_scalars: SimScalars;
@group(0) @binding(2) var<storage, read> ch_x: array<f32>;
@group(0) @binding(3) var<storage, read> ch_cur: array<f32>;
@group(0) @binding(4) var<storage, read> ch_prims: array<u32>;
@group(0) @binding(5) var<storage, read> ch_pairFirst: array<u32>;
@group(0) @binding(6) var<storage, read> ch_pairSecond: array<u32>;
@group(0) @binding(7) var<storage, read_write> ch_hdiag: array<atomic<u32>>;

fn ch_readX(idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(ch_x[o], ch_x[o + 1u], ch_x[o + 2u]);
}

fn ch_readCur(idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(ch_cur[o], ch_cur[o + 1u], ch_cur[o + 2u]);
}

fn atomicAddF32(idx: u32, delta: f32) {
    if (delta == 0.0) { return; }
    var oldBits = atomicLoad(&ch_hdiag[idx]);
    loop {
        let newVal = bitcast<f32>(oldBits) + delta;
        let res = atomicCompareExchangeWeak(&ch_hdiag[idx], oldBits, bitcast<u32>(newVal));
        if (res.exchanged) { break; }
        oldBits = res.old_value;
    }
}

fn addContactBlock(vid: u32, n: vec3<f32>, kn: f32, kf: f32, w2: f32) {
    if (w2 <= 0.0) { return; }
    let a = (kn - kf) * w2;
    let b = kf * w2;
    let ho = vid * 6u;
    atomicAddF32(ho + 0u, b + a * n.x * n.x);
    atomicAddF32(ho + 1u, b + a * n.y * n.y);
    atomicAddF32(ho + 2u, b + a * n.z * n.z);
    atomicAddF32(ho + 3u, a * n.x * n.y);
    atomicAddF32(ho + 4u, a * n.x * n.z);
    atomicAddF32(ho + 5u, a * n.y * n.z);
}

fn contactFrictionKf(rel: vec3<f32>, n: vec3<f32>, muLoad: f32, eps: f32) -> f32 {
    if (muLoad <= 0.0 || eps <= 0.0) { return 0.0; }
    let tang = rel - dot(rel, n) * n;
    let td = length(tang);
    return select(muLoad / max(td, 1.0e-9), (muLoad / eps) * (2.0 - td / eps), td < eps);
}

fn triClosest(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, p: vec3<f32>) -> vec3<f32> {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) { return vec3<f32>(1.0, 0.0, 0.0); }
    let bp = p - b;
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) { return vec3<f32>(0.0, 1.0, 0.0); }
    let vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        let v = d1 / (d1 - d3);
        return vec3<f32>(1.0 - v, v, 0.0);
    }
    let cp = p - c;
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) { return vec3<f32>(0.0, 0.0, 1.0); }
    let vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        let w = d2 / (d2 - d6);
        return vec3<f32>(1.0 - w, 0.0, w);
    }
    let va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return vec3<f32>(0.0, 1.0 - w, w);
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    return vec3<f32>(1.0 - v - w, v, w);
}

@compute @workgroup_size(128)
fn cblbfgs_contact_hdiag_vt(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let count = min(atomicLoad(&ch_scalars.vtCount), ch_u.maxVtPairs);
    let stride = nwg.x * 128u;
    let r = ch_u.clothRadius;
    let r2 = r * r;
    var pair = gid.x;
    while (pair < count) {
        let v0 = ch_pairFirst[pair];
        let face = ch_pairSecond[pair];
        let fo = face * 3u;
        let v1 = ch_prims[fo];
        let v2 = ch_prims[fo + 1u];
        let v3 = ch_prims[fo + 2u];
        let p = ch_readX(v0);
        let a = ch_readX(v1);
        let b = ch_readX(v2);
        let c = ch_readX(v3);
        let lo = min(a, min(b, c));
        let hi = max(a, max(b, c));
        let gap = max(max(lo - p, p - hi), vec3<f32>(0.0));
        if (dot(gap, gap) <= r2) {
            let bary = triClosest(a, b, c, p);
            let cl = a * bary.x + b * bary.y + c * bary.z;
            let sep = p - cl;
            let d2 = dot(sep, sep);
            if (d2 < r2 && d2 > 1.0e-20) {
                let d = sqrt(d2);
                let n = sep / d;
                let pen = r - d;
                let kn = 2.0 * ch_u.clothStiffness * (pen / r);
                let load = ch_u.clothStiffness * (pen / r) * pen;
                let rel = (p - ch_readCur(v0))
                        - bary.x * (a - ch_readCur(v1))
                        - bary.y * (b - ch_readCur(v2))
                        - bary.z * (c - ch_readCur(v3));
                let kf = contactFrictionKf(rel, n, ch_u.friction * load, ch_u.frictionEps);
                addContactBlock(v0, n, kn, kf, 1.0);
                addContactBlock(v1, n, kn, kf, bary.x * bary.x);
                addContactBlock(v2, n, kn, kf, bary.y * bary.y);
                addContactBlock(v3, n, kn, kf, bary.z * bary.z);
            }
        }
        pair += stride;
    }
}

@compute @workgroup_size(128)
fn cblbfgs_contact_hdiag_ee(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let count = min(atomicLoad(&ch_scalars.eeCount), ch_u.maxEePairs);
    let stride = nwg.x * 128u;
    let r = ch_u.clothRadius;
    let r2 = r * r;
    var pair = gid.x;
    while (pair < count) {
        let e0 = ch_pairFirst[pair];
        let e1 = ch_pairSecond[pair];
        let a0 = ch_prims[e0 * 2u];
        let a1 = ch_prims[e0 * 2u + 1u];
        let b0 = ch_prims[e1 * 2u];
        let b1 = ch_prims[e1 * 2u + 1u];
        let pa0 = ch_readX(a0); let pa1 = ch_readX(a1);
        let pb0 = ch_readX(b0); let pb1 = ch_readX(b1);
        let lo1 = min(pa0, pa1); let hi1 = max(pa0, pa1);
        let lo2 = min(pb0, pb1); let hi2 = max(pb0, pb1);
        let gap = max(max(lo1 - hi2, lo2 - hi1), vec3<f32>(0.0));
        if (dot(gap, gap) <= r2) {
            let d1 = pa1 - pa0; let d2 = pb1 - pb0; let rv = pa0 - pb0;
            let a = dot(d1, d1); let e = dot(d2, d2); let f = dot(d2, rv);
            var s = 0.0; var t = 0.0;
            if (a <= 1.0e-18 && e <= 1.0e-18) {
                s = 0.0; t = 0.0;
            } else if (a <= 1.0e-18) {
                t = clamp(f / e, 0.0, 1.0);
            } else {
                let c = dot(d1, rv);
                if (e <= 1.0e-18) {
                    s = clamp(-c / a, 0.0, 1.0);
                } else {
                    let b = dot(d1, d2);
                    let denom = a * e - b * b;
                    if (denom > ch_u.edgeParallelEps * a * e) {
                        s = clamp((b * f - c * e) / denom, 0.0, 1.0);
                    } else {
                        s = 0.5;
                    }
                    t = (b * s + f) / e;
                    if (t < 0.0) { t = 0.0; s = clamp(-c / a, 0.0, 1.0); }
                    else if (t > 1.0) { t = 1.0; s = clamp((b - c) / a, 0.0, 1.0); }
                }
            }
            let sep = (pa0 + d1 * s) - (pb0 + d2 * t);
            let dist2 = dot(sep, sep);
            if (dist2 < r2 && dist2 > 1.0e-20) {
                let d = sqrt(dist2);
                let n = sep / d;
                let pen = r - d;
                let kn = 2.0 * ch_u.clothStiffness * (pen / r);
                let load = ch_u.clothStiffness * (pen / r) * pen;
                let w0 = 1.0 - s; let w1 = s; let w2 = t - 1.0; let w3 = -t;
                let rel = w0 * (pa0 - ch_readCur(a0))
                        + w1 * (pa1 - ch_readCur(a1))
                        + w2 * (pb0 - ch_readCur(b0))
                        + w3 * (pb1 - ch_readCur(b1));
                let kf = contactFrictionKf(rel, n, ch_u.friction * load, ch_u.frictionEps);
                // Directed EE pairs in NeDO scatter only onto source edge endpoints (a0, a1)
                addContactBlock(a0, n, kn, kf, w0 * w0);
                addContactBlock(a1, n, kn, kf, w1 * w1);
            }
        }
        pair += stride;
    }
}

// =========================================================================
// 4. CB-LBFGS Reduce (6 storage buffers, 1 KB workgroup memory)
// =========================================================================

@group(0) @binding(0) var<uniform> rd_u: SimUniforms;
@group(0) @binding(1) var<storage, read> rd_cand: array<f32>;
@group(0) @binding(2) var<storage, read> rd_grad: array<f32>;
@group(0) @binding(3) var<storage, read> rd_hdiag: array<f32>;
@group(0) @binding(4) var<storage, read> rd_vecs: array<f32>;
@group(0) @binding(5) var<storage, read> rd_state: array<u32>;
@group(0) @binding(6) var<storage, read_write> rd_partials: array<f32>;

var<workgroup> rd_red: array<vec4<f32>, 64>;

fn wg_sum4(lid: u32, v: vec4<f32>) -> vec4<f32> {
    rd_red[lid] = v;
    workgroupBarrier();
    if (lid < 32u) { rd_red[lid] += rd_red[lid + 32u]; }
    workgroupBarrier();
    if (lid < 16u) { rd_red[lid] += rd_red[lid + 16u]; }
    workgroupBarrier();
    if (lid < 8u)  { rd_red[lid] += rd_red[lid + 8u]; }
    workgroupBarrier();
    if (lid < 4u)  { rd_red[lid] += rd_red[lid + 4u]; }
    workgroupBarrier();
    if (lid < 2u)  { rd_red[lid] += rd_red[lid + 2u]; }
    workgroupBarrier();
    let res = rd_red[0] + rd_red[1];
    workgroupBarrier();
    return res;
}

fn rd_v3(buf: ptr<storage, array<f32>, read>, idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(buf[o], buf[o + 1u], buf[o + 2u]);
}

@compute @workgroup_size(64)
fn cblbfgs_reduce(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let lid = lid_v.x;
    let i = wgid.x * 64u + lid;
    let V = rd_u.vertexCount;
    let iter0 = bitcast<i32>(rd_state[ST_SI + 0u]);
    let is_valid = (iter0 != 0) && (i < V);
    let count = select(0u, u32(max(bitcast<i32>(rd_state[ST_SI + 1u]), 0)), iter0 != 0);
    let base = wgid.x * 64u;

    var gi = vec3<f32>(0.0);
    var sn = vec3<f32>(0.0);
    var gp = vec3<f32>(0.0);
    var yn = vec3<f32>(0.0);
    var pg = vec3<f32>(0.0);
    var ms = vec3<f32>(0.0);
    var pyn = vec3<f32>(0.0);
    var inv = Sym3(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

    if (is_valid) {
        let xi = rd_v3(&rd_cand, i);
        gi = rd_v3(&rd_grad, i);
        sn = xi - rd_v3(&rd_vecs, VEC_XPREV * V + i);
        gp = rd_v3(&rd_vecs, VEC_GPREV * V + i);
        yn = gi - gp;
        let hi = ld_sym3(&rd_hdiag, i);
        inv = inv_sym3(hi);
        pg = mul_sym3(inv, gi);
        ms = mul_sym3(hi, sn);
        pyn = mul_sym3(inv, yn);
    }

    let c0 = wg_sum4(lid, vec4<f32>(dot(sn, yn), dot(sn, ms), dot(yn, pyn), dot(gi, sn)));
    let c1 = wg_sum4(lid, vec4<f32>(dot(gp, sn), dot(gi, pg), dot(yn, pg), 0.0));
    if (lid == 0u) {
        rd_partials[base + 0u] = c0.x;
        rd_partials[base + 1u] = c0.y;
        rd_partials[base + 2u] = c0.z;
        rd_partials[base + 3u] = c0.w;
        rd_partials[base + 4u] = c1.x;
        rd_partials[base + 5u] = c1.y;
        rd_partials[base + 6u] = c1.z;
    }

    if (lid >= 7u && lid < 58u) {
        rd_partials[base + lid] = 0.0;
    }
    workgroupBarrier();

    // Fixed uniform 6-slot loop so all workgroupBarriers are in statically uniform control flow
    for (var a = 0u; a < 6u; a = a + 1u) {
        let do_a = is_valid && (a < count);
        let sa = select(vec3<f32>(0.0), rd_v3(&rd_vecs, (VEC_SBASE + a) * V + i), do_a);
        let ya = select(vec3<f32>(0.0), rd_v3(&rd_vecs, (VEC_YBASE + a) * V + i), do_a);
        let pya = select(vec3<f32>(0.0), mul_sym3(inv, ya), do_a);

        let r0 = wg_sum4(lid, vec4<f32>(dot(sa, yn), dot(sn, ya), dot(ya, pyn), dot(sa, gi)));
        let r1 = wg_sum4(lid, vec4<f32>(dot(ya, pg), dot(ya, pya), 0.0, 0.0));
        if (lid == 0u && a < count) {
            rd_partials[base + 7u + a] = r0.x;
            rd_partials[base + 13u + a] = r0.y;
            rd_partials[base + 19u + a] = r0.z;
            rd_partials[base + 25u + a] = r0.w;
            rd_partials[base + 31u + a] = r1.x;
            rd_partials[base + upper_tri_idx(a, a)] = r1.y;
        }

        var b = 0u;
        while (b < a) {
            let y0 = select(vec3<f32>(0.0), rd_v3(&rd_vecs, (VEC_YBASE + b) * V + i), do_a);
            let y1 = select(vec3<f32>(0.0), rd_v3(&rd_vecs, (VEC_YBASE + b + 1u) * V + i), do_a && (b + 1u < a));
            let y2 = select(vec3<f32>(0.0), rd_v3(&rd_vecs, (VEC_YBASE + b + 2u) * V + i), do_a && (b + 2u < a));
            let y3 = select(vec3<f32>(0.0), rd_v3(&rd_vecs, (VEC_YBASE + b + 3u) * V + i), do_a && (b + 3u < a));
            let rb = wg_sum4(lid, vec4<f32>(dot(y0, pya), dot(y1, pya), dot(y2, pya), dot(y3, pya)));
            if (lid == 0u && a < count) {
                rd_partials[base + upper_tri_idx(b, a)] = rb.x;
                if (b + 1u < a) { rd_partials[base + upper_tri_idx(b + 1u, a)] = rb.y; }
                if (b + 2u < a) { rd_partials[base + upper_tri_idx(b + 2u, a)] = rb.z; }
                if (b + 3u < a) { rd_partials[base + upper_tri_idx(b + 3u, a)] = rb.w; }
            }
            b += 4u;
        }
    }
}

// =========================================================================
// 5. CB-LBFGS Finish + 6x6 Compact Solve (2 storage buffers, race-free!)
// =========================================================================

@group(0) @binding(0) var<uniform> fs_p: LbfgsParams;
@group(0) @binding(1) var<storage, read> fs_partials: array<f32>;
@group(0) @binding(2) var<storage, read_write> fs_state: array<u32>;

var<workgroup> fs_wf: array<f32, 64>;

fn st_get_i32(idx: u32) -> i32 { return bitcast<i32>(fs_state[ST_SI + idx]); }
fn st_set_i32(idx: u32, v: i32) { fs_state[ST_SI + idx] = bitcast<u32>(v); }
fn st_get_sf(idx: u32) -> f32 { return bitcast<f32>(fs_state[ST_SF + idx]); }
fn st_set_sf(idx: u32, v: f32) { fs_state[ST_SF + idx] = bitcast<u32>(v); }
fn st_set_c(idx: u32, v: f32) { fs_state[ST_COEFFS + idx] = bitcast<u32>(v); }

@compute @workgroup_size(64)
fn cblbfgs_finish_solve(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;

    var sum = 0.0;
    if (lid < 58u) {
        let nb = fs_p.nBlocks;
        for (var b = 0u; b < nb; b = b + 1u) {
            sum += fs_partials[b * 64u + lid];
        }
        fs_wf[lid] = sum;
    }
    workgroupBarrier();

    if (lid != 0u) { return; }

    let iter_in_step = st_get_i32(0u);
    if (iter_in_step == 0) {
        st_set_i32(0u, 1);
        st_set_i32(1u, 0);
        st_set_i32(8u, -1);
        st_set_sf(0u, 1.0);
        for (var j = 0u; j < 12u; j = j + 1u) { st_set_c(j, 0.0); }
        st_set_c(12u, fs_p.alpha0);
        st_set_c(13u, -1.0);
        st_set_c(14u, 1.0e30);
        return;
    }

    for (var j = 0u; j < 12u; j = j + 1u) { st_set_c(j, 0.0); }

    let sy_new = fs_wf[0];
    let sMs_new = fs_wf[1];
    let yPy_new = fs_wf[2];
    let gs_new = fs_wf[3];
    let gprev_s_new = fs_wf[4];
    let gPg = fs_wf[5];
    let ynew_Pg = fs_wf[6];
    st_set_c(14u, gPg);

    var step_scale = st_get_sf(0u);
    var write_slot: i32 = -1;
    var cnt = u32(max(st_get_i32(1u), 0));

    let severe_overshoot = (gprev_s_new < 0.0) && (gs_new > fs_p.clearThresh * (-gprev_s_new));
    let contact_kink = (yPy_new > 1.0e-24) && (sy_new < 0.15 * yPy_new);

    if (sy_new <= 0.0 || severe_overshoot || contact_kink) {
        cnt = 0u;
        if (gprev_s_new < 0.0 && gs_new > 0.0) {
            let opt = (-gprev_s_new) / max(gs_new - gprev_s_new, 1.0e-24);
            step_scale = clamp(opt, 0.35, 0.85);
        } else if (contact_kink) {
            step_scale = clamp(step_scale * 0.75, 0.4, 0.85);
        } else {
            step_scale = 0.5;
        }
    } else {
        let denom = sqrt(max(sMs_new * yPy_new, 0.0));
        if (denom > 1.0e-24 && sy_new > 1.0e-4 * denom && sy_new >= 0.20 * yPy_new) {
            var ws: u32 = 0u;
            if (cnt < 6u) {
                ws = cnt;
                st_set_i32(2u + cnt, i32(ws));
                cnt += 1u;
            } else {
                ws = u32(st_get_i32(2u));
                for (var j = 0u; j < 5u; j = j + 1u) {
                    st_set_i32(2u + j, st_get_i32(3u + j));
                }
                st_set_i32(7u, i32(ws));
            }
            write_slot = i32(ws);
            for (var j = 0u; j < 6u; j = j + 1u) {
                st_set_sf(1u + j * 6u + ws, fs_wf[7u + j]);
                st_set_sf(1u + ws * 6u + j, fs_wf[13u + j]);
            }
            st_set_sf(1u + ws * 6u + ws, sy_new);
            fs_wf[25u + ws] = gs_new;
            fs_wf[31u + ws] = ynew_Pg;
            for (var j = 0u; j < 6u; j = j + 1u) {
                let idx = upper_tri_idx(j, ws);
                fs_wf[idx] = select(fs_wf[19u + j], yPy_new, j == ws);
            }
        }
        if (gprev_s_new < 0.0 && gs_new > 0.0) {
            let opt = (-gprev_s_new) / max(gs_new - gprev_s_new, 1.0e-24);
            step_scale = clamp(0.4 * step_scale + 0.6 * opt, 0.4, 1.0);
        } else {
            step_scale = min(1.0, step_scale * 1.15);
        }
    }

    st_set_i32(0u, iter_in_step + 1);
    st_set_i32(1u, i32(cnt));
    st_set_i32(8u, write_slot);
    st_set_sf(0u, step_scale);

    if (cnt == 0u) {
        st_set_c(12u, fs_p.alpha0);
        st_set_c(13u, -step_scale);
        return;
    }

    var R: array<array<f32, 6>, 6>;
    var MY: array<array<f32, 6>, 6>;
    var uv: array<f32, 6>;
    var vv: array<f32, 6>;
    var dv: array<f32, 6>;
    var wv: array<f32, 6>;
    var csv: array<f32, 6>;
    var ord: array<u32, 6>;

    for (var a = 0u; a < cnt; a = a + 1u) {
        ord[a] = u32(st_get_i32(2u + a));
    }
    for (var a = 0u; a < cnt; a = a + 1u) {
        let sa = ord[a];
        uv[a] = fs_wf[25u + sa];
        vv[a] = fs_wf[31u + sa];
        dv[a] = st_get_sf(1u + sa * 6u + sa);
        for (var b = 0u; b < cnt; b = b + 1u) {
            let sb = ord[b];
            R[a][b] = select(0.0, st_get_sf(1u + sa * 6u + sb), a <= b);
            MY[a][b] = fs_wf[upper_tri_idx(sa, sb)];
        }
    }

    let last = cnt - 1u;
    let gamma = clamp(dv[last] / max(MY[last][last], 1.0e-24), 0.1, fs_p.gammaMax);

    var ok = true;
    for (var ii = 0u; ii < cnt; ii = ii + 1u) {
        let a = cnt - 1u - ii;
        var rhs = uv[a];
        for (var b = a + 1u; b < cnt; b = b + 1u) {
            rhs -= R[a][b] * wv[b];
        }
        if (abs(R[a][a]) <= 1.0e-30) { ok = false; wv[a] = 0.0; }
        else { wv[a] = rhs / R[a][a]; }
    }
    for (var a = 0u; a < cnt; a = a + 1u) {
        var my_w = 0.0;
        for (var b = 0u; b < cnt; b = b + 1u) {
            my_w += MY[a][b] * wv[b];
        }
        var rhs = dv[a] * wv[a] + gamma * (my_w - vv[a]);
        for (var b = 0u; b < a; b = b + 1u) {
            rhs -= R[b][a] * csv[b];
        }
        if (abs(R[a][a]) <= 1.0e-30) { ok = false; csv[a] = 0.0; }
        else { csv[a] = rhs / R[a][a]; }
    }

    var v_dot_w = 0.0;
    var u_dot_cs = 0.0;
    var max_r = 0.0;
    let inv_sq_gPg = inverseSqrt(max(gPg, 1.0e-30));
    for (var a = 0u; a < cnt; a = a + 1u) {
        v_dot_w += vv[a] * wv[a];
        u_dot_cs += uv[a] * csv[a];
        let sq_d = sqrt(max(dv[a], 1.0e-30)) * inv_sq_gPg;
        max_r = max(max_r, max(abs(csv[a]) * sq_d, abs(wv[a]) * sq_d));
    }
    let gHg = gamma * (gPg - v_dot_w) + u_dot_cs;
    let gHgFinite = (gHg == gHg) && (abs(gHg) < 1.0e35);
    if (!ok || !gHgFinite || gHg <= 0.05 * gPg || max_r > 8.0) {
        st_set_i32(1u, 0);
        st_set_i32(8u, -1);
        st_set_c(12u, fs_p.alpha0);
        st_set_c(13u, -step_scale);
    } else {
        for (var a = 0u; a < cnt; a = a + 1u) {
            let sa = ord[a];
            st_set_c(sa, csv[a]);
            st_set_c(6u + sa, -wv[a]);
        }
        st_set_c(12u, gamma);
        st_set_c(13u, -step_scale);
    }
}

// =========================================================================
// 6. CB-LBFGS Apply + Commit History + Init DAT (8 storage buffers exact!)
// =========================================================================

@group(0) @binding(0) var<uniform> ap_u: SimUniforms;
@group(0) @binding(1) var<uniform> ap_p: LbfgsParams;
@group(0) @binding(2) var<storage, read_write> ap_scalars: SimScalars;
@group(0) @binding(3) var<storage, read> ap_cand: array<f32>;
@group(0) @binding(4) var<storage, read> ap_grad: array<f32>;
@group(0) @binding(5) var<storage, read> ap_hdiag: array<f32>;
@group(0) @binding(6) var<storage, read_write> ap_vecs: array<f32>;
@group(0) @binding(7) var<storage, read> ap_state: array<u32>;
@group(0) @binding(8) var<storage, read_write> ap_disp: array<f32>;
@group(0) @binding(9) var<storage, read_write> ap_fractions: array<atomic<u32>>;

fn ap_ldV3_ro(buf: ptr<storage, array<f32>, read>, idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(buf[o], buf[o + 1u], buf[o + 2u]);
}

fn ap_ldV3_rw(buf: ptr<storage, array<f32>, read_write>, idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(buf[o], buf[o + 1u], buf[o + 2u]);
}

fn ap_stV3(buf: ptr<storage, array<f32>, read_write>, idx: u32, v: vec3<f32>) {
    let o = idx * 3u;
    buf[o] = v.x;
    buf[o + 1u] = v.y;
    buf[o + 2u] = v.z;
}

@compute @workgroup_size(64)
fn cblbfgs_apply_dat_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i == 0u) {
        atomicStore(&ap_scalars.refreshFlag, 0u);
    }
    let V = ap_u.vertexCount;
    if (i >= V) { return; }

    let cnt = bitcast<i32>(ap_state[ST_SI + 1u]);
    let write_slot = bitcast<i32>(ap_state[ST_SI + 8u]);
    let gamma = bitcast<f32>(ap_state[ST_COEFFS + 12u]);
    let neg_scale = bitcast<f32>(ap_state[ST_COEFFS + 13u]);
    let mvd = ap_p.maxVertDisp;

    let xi = ap_ldV3_ro(&ap_cand, i);
    let gi = ap_ldV3_ro(&ap_grad, i);

    if (write_slot >= 0) {
        let ws = u32(write_slot);
        let sn = xi - ap_ldV3_rw(&ap_vecs, VEC_XPREV * V + i);
        let yn = gi - ap_ldV3_rw(&ap_vecs, VEC_GPREV * V + i);
        ap_stV3(&ap_vecs, (VEC_SBASE + ws) * V + i, sn);
        ap_stV3(&ap_vecs, (VEC_YBASE + ws) * V + i, yn);
    }
    ap_stV3(&ap_vecs, VEC_XPREV * V + i, xi);
    ap_stV3(&ap_vecs, VEC_GPREV * V + i, gi);

    var q = gi;
    var sc = vec3<f32>(0.0);
    if (cnt > 0) {
        for (var slot = 0u; slot < 6u; slot = slot + 1u) {
            let cs = bitcast<f32>(ap_state[ST_COEFFS + slot]);
            let cy = bitcast<f32>(ap_state[ST_COEFFS + 6u + slot]);
            if (cs != 0.0 || cy != 0.0) {
                q += ap_ldV3_rw(&ap_vecs, (VEC_YBASE + slot) * V + i) * cy;
                sc += ap_ldV3_rw(&ap_vecs, (VEC_SBASE + slot) * V + i) * cs;
            }
        }
    }

    let hi = ld_sym3(&ap_hdiag, i);
    let inv = inv_sym3(hi);
    var u = (mul_sym3(inv, q) * gamma + sc) * neg_scale;
    if (mvd > 0.0) {
        let u2 = dot(u, u);
        if (u2 > mvd * mvd) {
            u *= mvd * inverseSqrt(u2);
        }
    }

    ap_stV3(&ap_disp, i, u);
    atomicStore(&ap_fractions[i], bitcast<u32>(1.0f));
}
