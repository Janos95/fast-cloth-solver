// @SUBGROUP_ENABLE
// =========================================================================
// Pure-WGSL Fused Gradient + 3x3 Block-Diagonal Hessian + Compact L-BFGS (M = 6)
// WebGPU backend for fast-cloth-solver:
//   - 100% FP32, portable workgroup reductions (no optional subgroups)
//   - Lock-free linked-list contact nodes carrying gradient (vec3) and
//     normal+friction 3x3 Hessian (Sym3) without float CAS atomics
//   - Interleaved [grad.xyz, volVec.xyz] per tet corner
//   - Iter-0 fast path (skips reduce and 6x6 solve)
//   - 128-wide reduce bounded by active history count (<= 6)
//   - <= 8 storage buffers/stage & <= 6.5 KB workgroup memory
//     (within minimum WebGPU limits across Chrome, Safari, Firefox, Dawn)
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
    maxIter: u32,
    _pad1: u32,
    _pad2: u32,
};

struct TwoLevelParams {
    V: u32,
    c0: f32,
    c1: f32,
    maxVertDisp: f32,
    volHScale: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

// 32-byte (2x vec4) aligned contact node: exact FP32 grad + rank-1+iso Hessian (b*I + a*n*n^T)
struct CbContactNode {
    next: u32,
    gx: f32, gy: f32, gz: f32,
    a: f32, b: f32, nxy: u32, nz: u32,
};

// Packed lbfgsState (array<u32>, 128 entries):
//   [0..15]  : si (i32)  — si[0]=iter_in_step, si[1]=cnt, si[2..7]=ring order, si[8]=write_slot, si[9]=skipSave
//   [16..79] : sf (f32)  — sf[0]=step_scale, sf[1..36]=S^T Y matrix (6x6)
//   [80..95] : coeffs(f32)— [0..5]=cs, [6..11]=cy, [12]=gamma, [13]=neg_scale, [14]=gPg
const ST_SI: u32 = 0u;
const ST_SF: u32 = 16u;
const ST_COEFFS: u32 = 80u;

// Packed interleaved lbfgsVecs (array<f32>, 7 * V * 9 floats = 21 * V * 3 floats):
//   block 0      : per-vertex [xprev(3), gprev(3), gTilPrev(3)] (36 B contiguous)
//   blocks 1..6  : per-vertex [s(3), y(3), yTil(3)] for history slot 0..5 (36 B contiguous)
const S2_INV_U16: f32 = 1.0 / 65535.0;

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

// Column-major upper triangle indexing: hi=0 -> 37; hi=1 -> 38..39; hi=2 -> 40..42; ... hi=5 -> 52..57
fn upper_tri_idx(a: u32, b: u32) -> u32 {
    let lo = min(a, b);
    let hi = max(a, b);
    return 37u + (hi * (hi + 1u)) / 2u + lo;
}

fn maxComp3(v: vec3<f32>) -> f32 {
    return max(v.x, max(v.y, v.z));
}

fn contactLoadCubic(distance: f32, radius: f32, stiffness: f32) -> f32 {
    let pen = max(radius - distance, 0.0);
    return stiffness * (pen / radius) * pen;
}

fn frictionGradAndKf(rel: vec3<f32>, n: vec3<f32>, muLoad: f32, eps: f32) -> vec4<f32> {
    if (muLoad <= 0.0 || eps <= 0.0) {
        return vec4<f32>(0.0);
    }
    let tang = rel - dot(rel, n) * n;
    let td = length(tang);
    if (td <= 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, (muLoad / eps) * 2.0);
    }
    let ratio = min(td / eps, 1.0);
    let deriv = select(muLoad, muLoad * ratio * (2.0 - ratio), td < eps);
    var grad = deriv * (tang / td);
    grad -= dot(grad, n) * n;
    let kf = select(muLoad / max(td, 1.0e-9), (muLoad / eps) * (2.0 - td / eps), td < eps);
    return vec4<f32>(grad, kf);
}

// =========================================================================
// 1. Fused Tet Elasticity Gradient + Volumetric Rank-1 SPD Hessian
//    Writes interleaved [gx, gy, gz, vx, vy, vz] per corner (6 storage buffers)
// =========================================================================

@group(0) @binding(0) var<uniform> th_u: SimUniforms;
@group(0) @binding(1) var<uniform> th_tl: TwoLevelParams;
@group(0) @binding(2) var<storage, read_write> th_scalars: SimScalars;
@group(0) @binding(3) var<storage, read> th_x: array<f32>;
@group(0) @binding(4) var<storage, read> th_tets: array<u32>;
@group(0) @binding(5) var<storage, read> th_dmInv: array<f32>;
@group(0) @binding(6) var<storage, read> th_tetVol: array<f32>;
@group(0) @binding(7) var<storage, read_write> th_cornerGH: array<f32>;

fn th_readV3(idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(th_x[o], th_x[o + 1u], th_x[o + 2u]);
}

@compute @workgroup_size(64)
fn cb_tet_grad_hdiag(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    if (t == 0u) {
        atomicStore(&th_scalars.contribCount, 0u);
    }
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
    let f0 = f[0];
    let f1 = f[1];
    let f2 = f[2];

    let c0 = cross(f1, f2);
    let c1 = cross(f2, f0);
    let c2 = cross(f0, f1);

    let detF = dot(f0, c0);
    let pressure = th_u.lam * (detF - th_u.alpha);

    let stress = mat3x3<f32>(
        th_u.mu * f0 + pressure * c0,
        th_u.mu * f1 + pressure * c1,
        th_u.mu * f2 + pressure * c2,
    );

    let vol = th_tetVol[t];
    let h = vol * (stress * transpose(dm));
    let gj = h[0];
    let gk = h[1];
    let gl = h[2];
    let gi = -gj - gk - gl;

    let vscale = th_tl.volHScale + (1.0 - th_tl.volHScale) * clamp(abs(detF - 1.0) * 2.0, 0.0, 1.0);
    let scale = sqrt(max(vol * th_u.lam * vscale, 0.0));
    let vj = (c0 * dm[0].x + c1 * dm[1].x + c2 * dm[2].x) * scale;
    let vk = (c0 * dm[0].y + c1 * dm[1].y + c2 * dm[2].y) * scale;
    let vl = (c0 * dm[0].z + c1 * dm[1].z + c2 * dm[2].z) * scale;
    let vi = -(vj + vk + vl);

    // Interleaved [gx, gy, gz, vx, vy, vz] per corner (t * 4 + corner) * 6
    let co = t * 24u;
    th_cornerGH[co + 0u]  = gi.x; th_cornerGH[co + 1u]  = gi.y; th_cornerGH[co + 2u]  = gi.z;
    th_cornerGH[co + 3u]  = vi.x; th_cornerGH[co + 4u]  = vi.y; th_cornerGH[co + 5u]  = vi.z;

    th_cornerGH[co + 6u]  = gj.x; th_cornerGH[co + 7u]  = gj.y; th_cornerGH[co + 8u]  = gj.z;
    th_cornerGH[co + 9u]  = vj.x; th_cornerGH[co + 10u] = vj.y; th_cornerGH[co + 11u] = vj.z;

    th_cornerGH[co + 12u] = gk.x; th_cornerGH[co + 13u] = gk.y; th_cornerGH[co + 14u] = gk.z;
    th_cornerGH[co + 15u] = vk.x; th_cornerGH[co + 16u] = vk.y; th_cornerGH[co + 17u] = vk.z;

    th_cornerGH[co + 18u] = gl.x; th_cornerGH[co + 19u] = gl.y; th_cornerGH[co + 20u] = gl.z;
    th_cornerGH[co + 21u] = vl.x; th_cornerGH[co + 22u] = vl.y; th_cornerGH[co + 23u] = vl.z;
}

// =========================================================================
// 2. Fused Narrowband Self-Contact Gradient + 3x3 Hessian (VT + Undirected EE)
//    Single fused indirect dispatch, 8 storage buffers exact, zero float CAS!
// =========================================================================

struct BpContactParams {
    offFaces: u32,
    offEdges: u32,
    offGradVt: u32,
    offGradEe: u32,
};

@group(0) @binding(0) var<uniform> cc_u: SimUniforms;
@group(0) @binding(1) var<uniform> cc_bp: BpContactParams;
@group(0) @binding(2) var<storage, read_write> cc_scalars: SimScalars;
@group(0) @binding(3) var<storage, read> cc_x: array<f32>;
@group(0) @binding(4) var<storage, read> cc_cur: array<f32>;
@group(0) @binding(5) var<storage, read> cc_pairs: array<u32>;
@group(0) @binding(6) var<storage, read> cc_meta: array<u32>;
@group(0) @binding(7) var<storage, read_write> cc_contactHeads: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> cc_contribs: array<CbContactNode>;

var<workgroup> cc_wgCnt: atomic<u32>;
var<workgroup> cc_wgBase: u32;
var<workgroup> cc_uWgVt: u32;
var<workgroup> cc_uCount: u32;

fn cc_readX(idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(cc_x[o], cc_x[o + 1u], cc_x[o + 2u]);
}

fn cc_readCur(idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(cc_cur[o], cc_cur[o + 1u], cc_cur[o + 2u]);
}

fn writeContactNode(slot: u32, vid: u32, w: f32, fBase: vec3<f32>, nxy: u32, nz: u32, knSubKf: f32, kf: f32) {
    if (slot < cc_u.maxContribs) {
        let prev = atomicExchange(&cc_contactHeads[vid], slot + 1u);
        let g = fBase * w;
        let w2 = w * w;
        cc_contribs[slot] = CbContactNode(prev, g.x, g.y, g.z, knSubKf * w2, kf * w2, nxy, nz);
    } else {
        atomicStore(&cc_scalars.contribOverflow, 1u);
    }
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

// @SUBGROUP_FALLBACK_START
fn cc_alloc_slots(lid: u32, _sgLane: u32, nEmit: u32) -> u32 {
    if (lid == 0u) { atomicStore(&cc_wgCnt, 0u); }
    workgroupBarrier();
    var localOff = 0u;
    if (nEmit > 0u) { localOff = atomicAdd(&cc_wgCnt, nEmit); }
    workgroupBarrier();
    if (lid == 0u) {
        let tot = atomicLoad(&cc_wgCnt);
        cc_wgBase = select(0u, atomicAdd(&cc_scalars.contribCount, tot), tot > 0u);
    }
    workgroupBarrier();
    let res = cc_wgBase + localOff;
    workgroupBarrier();
    return res;
}
// @SUBGROUP_VARIANT_START
/*
fn cc_alloc_slots(_lid: u32, sgLane: u32, nEmit: u32) -> u32 {
    let sgTot = subgroupAdd(nEmit);
    let sgOff = subgroupExclusiveAdd(nEmit);
    var sgBase = 0u;
    if (sgTot > 0u && sgLane == 0u) {
        sgBase = atomicAdd(&cc_scalars.contribCount, sgTot);
    }
    return subgroupBroadcastFirst(sgBase) + sgOff;
}
*/
// @SUBGROUP_END

@compute @workgroup_size(128)
fn cb_contact_vtee_grad_hdiag(
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
    // @SUBGROUP_FALLBACK_START
    // @SUBGROUP_VARIANT_START
    /* @builtin(subgroup_invocation_id) sgLane: u32, */
    // @SUBGROUP_END
) {
    // @SUBGROUP_FALLBACK_START
    let sgLane = 0u;
    // @SUBGROUP_VARIANT_START
    /* */
    // @SUBGROUP_END
    let lid = lid_v.x;
    if (lid == 0u) {
        let wvt = cc_meta[23u]; // M_GRAD_WG_VT
        cc_uWgVt = wvt;
        cc_uCount = select(cc_meta[3u], cc_meta[2u], wgid.x < wvt);
    }
    let wgVt = workgroupUniformLoad(&cc_uWgVt);
    let count = workgroupUniformLoad(&cc_uCount);
    let r = cc_u.clothRadius;
    let r2 = r * r;
    // Continuous 5% proximity Hessian shell (exact gradient/friction stays strictly d < r):
    // prevents the cubic barrier's kn->0 cliff at d=r from causing blind contact-entry slams.
    let rH = r * 1.05;
    let rH2 = rH * rH;
    let rPad = max(rH, r + 5.0e-5);
    let rPad2 = rPad * rPad;

    if (wgid.x < wgVt) {
        let stride = wgVt * 128u;
        let base = cc_bp.offGradVt;
        for (var baseP = wgid.x * 128u; baseP < count; baseP += stride) {
            let pair = baseP + lid;
            var nEmit = 0u;
            var v0 = 0u; var v1 = 0u; var v2 = 0u; var v3 = 0u;
            var w = vec4<f32>(0.0);
            var fBase = vec3<f32>(0.0);
            var nxy = 0u; var nz = 0u;
            var knSubKf = 0.0; var kf = 0.0;

            if (pair < count) {
                let pk0 = cc_pairs[base + pair * 2u];
                let pk1 = cc_pairs[base + pair * 2u + 1u];
                v0 = pk0 & 0xFFFFu; v1 = pk0 >> 16u;
                v2 = pk1 & 0xFFFFu; v3 = pk1 >> 16u;
                let p = cc_readX(v0);
                let a = cc_readX(v1);
                let b = cc_readX(v2);
                let c = cc_readX(v3);

                let lo = min(a, min(b, c));
                let hi = max(a, max(b, c));
                let gap = max(max(lo - p, p - hi), vec3<f32>(0.0));
                if (dot(gap, gap) <= rPad2) {
                    let ab = b - a;
                    let ac = c - a;
                    let axis = cross(ab, ac);
                    let axisSq = dot(axis, axis);
                    let ptAxis = dot(p - a, axis);
                    if (ptAxis * ptAxis <= rPad2 * axisSq || axisSq <= 1.0e-12) {
                        let bary = triClosest(a, b, c, p);
                        let cl = a * bary.x + b * bary.y + c * bary.z;
                        let sep = p - cl;
                        let d2 = dot(sep, sep);
                        if (d2 < rH2 && d2 > 0.0) {
                            let d = sqrt(d2);
                            let n = sep / d;
                            w = vec4<f32>(1.0, -bary.x, -bary.y, -bary.z);
                            let rel = w.x * (p - cc_readCur(v0))
                                    + w.y * (a - cc_readCur(v1))
                                    + w.z * (b - cc_readCur(v2))
                                    + w.w * (c - cc_readCur(v3));
                            let pad = min(rH - r, 0.5 * length(rel));
                            let penEff = (r + pad) - d;
                            if (d2 < r2 || penEff > 0.005 * r) {
                                let kn = 2.0 * cc_u.clothStiffness * (penEff / r);
                                if (d2 < r2) {
                                    let pen = r - d;
                                    let load = cc_u.clothStiffness * (pen / r) * pen;
                                    let fgk = frictionGradAndKf(rel, n, cc_u.friction * load, cc_u.frictionEps);
                                    fBase = -load * n + fgk.xyz;
                                    kf = fgk.w;
                                }
                                knSubKf = kn - kf;
                                nxy = pack2x16snorm(vec2<f32>(n.x, n.y));
                                nz = pack2x16snorm(vec2<f32>(n.z, 0.0));
                                nEmit = 1u + u32(w.y != 0.0) + u32(w.z != 0.0) + u32(w.w != 0.0);
                            }
                        }
                    }
                }
            }
            var slot = cc_alloc_slots(lid, sgLane, nEmit);
            if (nEmit > 0u) {
                writeContactNode(slot, v0, w.x, fBase, nxy, nz, knSubKf, kf); slot += 1u;
                if (w.y != 0.0) { writeContactNode(slot, v1, w.y, fBase, nxy, nz, knSubKf, kf); slot += 1u; }
                if (w.z != 0.0) { writeContactNode(slot, v2, w.z, fBase, nxy, nz, knSubKf, kf); slot += 1u; }
                if (w.w != 0.0) { writeContactNode(slot, v3, w.w, fBase, nxy, nz, knSubKf, kf); }
            }
        }
    } else {
        if (lid == 0u) { cc_uWgVt = cc_meta[24u]; } // M_GRAD_WG_EE
        let wgEe = workgroupUniformLoad(&cc_uWgVt);
        let stride = wgEe * 128u;
        let base = cc_bp.offGradEe;
        for (var baseP = (wgid.x - wgVt) * 128u; baseP < count; baseP += stride) {
            let pair = baseP + lid;
            var nEmit = 0u;
            var a0 = 0u; var a1 = 0u; var b0 = 0u; var b1 = 0u;
            var w = vec4<f32>(0.0);
            var fBase = vec3<f32>(0.0);
            var nxy = 0u; var nz = 0u;
            var knSubKf = 0.0; var kf = 0.0;

            if (pair < count) {
                let pk0 = cc_pairs[base + pair * 2u];
                let pk1 = cc_pairs[base + pair * 2u + 1u];
                a0 = pk0 & 0xFFFFu; a1 = pk0 >> 16u;
                b0 = pk1 & 0xFFFFu; b1 = pk1 >> 16u;
                let pa0 = cc_readX(a0); let pa1 = cc_readX(a1);
                let pb0 = cc_readX(b0); let pb1 = cc_readX(b1);

                let lo1 = min(pa0, pa1); let hi1 = max(pa0, pa1);
                let lo2 = min(pb0, pb1); let hi2 = max(pb0, pb1);
                let gap = max(max(lo1 - hi2, lo2 - hi1), vec3<f32>(0.0));
                if (dot(gap, gap) <= rPad2) {
                    let d1 = pa1 - pa0; let d2 = pb1 - pb0;
                    let axis = cross(d1, d2);
                    let axisSq = dot(axis, axis);
                    let sepAxis = dot(pb0 - pa0, axis);
                    if (sepAxis * sepAxis <= rPad2 * axisSq || axisSq <= 1.0e-12) {
                        let rv = pa0 - pb0;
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
                                if (denom > cc_u.edgeParallelEps * a * e) {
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
                        if (dist2 < rH2 && dist2 > 0.0) {
                            let d = sqrt(dist2);
                            let n = sep / d;
                            w = vec4<f32>(1.0 - s, s, t - 1.0, -t);
                            let rel = w.x * (pa0 - cc_readCur(a0))
                                    + w.y * (pa1 - cc_readCur(a1))
                                    + w.z * (pb0 - cc_readCur(b0))
                                    + w.w * (pb1 - cc_readCur(b1));
                            let pad = min(rH - r, 0.5 * length(rel));
                            let penEff = (r + pad) - d;
                            if (dist2 < r2 || penEff > 0.005 * r) {
                                let kn = 2.0 * cc_u.clothStiffness * (penEff / r);
                                if (dist2 < r2) {
                                    let pen = r - d;
                                    let load = cc_u.clothStiffness * (pen / r) * pen;
                                    let fgk = frictionGradAndKf(rel, n, cc_u.friction * load, cc_u.frictionEps);
                                    fBase = -load * n + fgk.xyz;
                                    kf = fgk.w;
                                }
                                knSubKf = kn - kf;
                                nxy = pack2x16snorm(vec2<f32>(n.x, n.y));
                                nz = pack2x16snorm(vec2<f32>(n.z, 0.0));
                                nEmit = u32(w.x != 0.0) + u32(w.y != 0.0) + u32(w.z != 0.0) + u32(w.w != 0.0);
                            }
                        }
                    }
                }
            }
            var slot = cc_alloc_slots(lid, sgLane, nEmit);
            if (nEmit > 0u) {
                if (w.x != 0.0) { writeContactNode(slot, a0, w.x, fBase, nxy, nz, knSubKf, kf); slot += 1u; }
                if (w.y != 0.0) { writeContactNode(slot, a1, w.y, fBase, nxy, nz, knSubKf, kf); slot += 1u; }
                if (w.z != 0.0) { writeContactNode(slot, b0, w.z, fBase, nxy, nz, knSubKf, kf); slot += 1u; }
                if (w.w != 0.0) { writeContactNode(slot, b1, w.w, fBase, nxy, nz, knSubKf, kf); }
            }
        }
    }
}

// =========================================================================
// 3. Fused Gather + Contact List + Vertex Energy + Body Contact + StaticH
//    8 storage buffers: cornerGH, elemCsr, contactHeads, contribs,
//                       x, stepAux, grad, hdiag
//    elemCsr: [vRowPtr(V+1), vCorner]
//    stepAux: [restMassH(5V), dyn12(12V: cur.xyz, inertial.xyz, bPt.xyz, bN.xyz)]
// =========================================================================

@group(0) @binding(0) var<uniform> gv_u: SimUniforms;
@group(0) @binding(1) var<storage, read> gv_cornerGH: array<f32>;
@group(0) @binding(2) var<storage, read> gv_elemCsr: array<u32>;
@group(0) @binding(3) var<storage, read_write> gv_contactHeads: array<u32>;
@group(0) @binding(4) var<storage, read> gv_contribs: array<CbContactNode>;
@group(0) @binding(5) var<storage, read> gv_x: array<f32>;
@group(0) @binding(6) var<storage, read> gv_stepAux: array<f32>;
@group(0) @binding(7) var<storage, read_write> gv_gradP: array<f32>;

fn finishVertexEnergy(
    i: u32,
    gIn: vec3<f32>,
    h00In: f32, h11In: f32, h22In: f32,
    h01In: f32, h02In: f32, h12In: f32
) {
    let V = gv_u.vertexCount;
    var g = gIn;
    var h00 = h00In; var h11 = h11In; var h22 = h22In;
    var h01 = h01In; var h02 = h02In; var h12 = h12In;

    // Non-atomic read & conditional clear: cb_contact_vtee_grad_hdiag finished in a prior pass,
    // and skipping the write when link == 0 avoids dirtying cache lines on contact-free vertices.
    var link = gv_contactHeads[i];
    if (link != 0u) {
        gv_contactHeads[i] = 0u;
        while (link != 0u) {
            let node = gv_contribs[link - 1u];
            g.x += node.gx; g.y += node.gy; g.z += node.gz;
            let nxy = unpack2x16snorm(node.nxy);
            let nz = unpack2x16snorm(node.nz).x;
            let a = node.a;
            let b = node.b;
            h00 += b + a * nxy.x * nxy.x;
            h11 += b + a * nxy.y * nxy.y;
            h22 += b + a * nz * nz;
            h01 += a * nxy.x * nxy.y;
            h02 += a * nxy.x * nz;
            h12 += a * nxy.y * nz;
            link = node.next;
        }
    }

    let o = i * 3u;
    let xi = vec3<f32>(gv_x[o], gv_x[o + 1u], gv_x[o + 2u]);

    let rmo = i * 5u;
    let m = gv_stepAux[rmo + 3u];
    let staticH = gv_stepAux[rmo + 4u];

    // Single contiguous 12-float (48B) cache line for [cur, inertial, bPt, bN]
    let dOff = 5u * V + i * 12u;
    let cur = vec3<f32>(gv_stepAux[dOff + 0u], gv_stepAux[dOff + 1u], gv_stepAux[dOff + 2u]);
    let inrt = vec3<f32>(gv_stepAux[dOff + 3u], gv_stepAux[dOff + 4u], gv_stepAux[dOff + 5u]);

    var iso = staticH + m * gv_u.invDt2;
    g += (m * gv_u.invDt2) * (xi - inrt);
    if (gv_u.massDamping > 0.0) {
        let md = m * gv_u.massDamping / gv_u.dt;
        g += md * (xi - cur);
        iso += md;
    }
    g.y += gv_u.gravity * m;
    h00 += iso; h11 += iso; h22 += iso;

    // Body contact (ground box / sphere) normal + Coulomb friction grad & Hessian
    let bPt = vec3<f32>(gv_stepAux[dOff + 6u], gv_stepAux[dOff + 7u], gv_stepAux[dOff + 8u]);
    let bN = vec3<f32>(gv_stepAux[dOff + 9u], gv_stepAux[dOff + 10u], gv_stepAux[dOff + 11u]);
    let gap = dot(xi - bPt, bN);
    let pen = max(gv_u.bodyRadius - gap, 0.0);
    if (pen > 0.0) {
        let load = gv_u.bodyStiffness * (pen / gv_u.bodyRadius) * pen;
        g -= load * bN;
        let kn = 2.0 * gv_u.bodyStiffness * (pen / gv_u.bodyRadius);

        var rel = xi - cur;
        let onSphere = gv_u.sphereRadius > 0.0 && bPt.y > 1.0e-6;
        if (onSphere && gv_u.sphereTurn != 0.0) {
            let s = sin(gv_u.sphereTurn);
            let c = 1.0 - cos(gv_u.sphereTurn);
            rel -= vec3<f32>(c * bPt.x + s * bPt.z, 0.0, c * bPt.z - s * bPt.x);
        }
        let fgk = frictionGradAndKf(rel, bN, gv_u.bodyFriction * load, gv_u.frictionEps);
        g += fgk.xyz;
        let kf = fgk.w;
        let a = kn - kf;
        h00 += kf + a * bN.x * bN.x;
        h11 += kf + a * bN.y * bN.y;
        h22 += kf + a * bN.z * bN.z;
        h01 += a * bN.x * bN.y;
        h02 += a * bN.x * bN.z;
        h12 += a * bN.y * bN.z;
    }

    // Interactive pull spring grad + isotropic stiffness
    if (gv_u.grabStiffness > 0.0 && gv_u.grabVertex < V) {
        let iRest = vec3<f32>(gv_stepAux[rmo], gv_stepAux[rmo + 1u], gv_stepAux[rmo + 2u]);
        let go = gv_u.grabVertex * 5u;
        let gRest = vec3<f32>(gv_stepAux[go], gv_stepAux[go + 1u], gv_stepAux[go + 2u]);
        let rDiff = iRest - gRest;
        let r2 = dot(rDiff, rDiff);
        let sigma2 = gv_u.grabRadius * gv_u.grabRadius;
        let sheetSize = max(1u, V / 3u);
        let sameSheet = gv_u.sphereRadius == 0.0 || i / sheetSize == gv_u.grabVertex / sheetSize;
        if (sameSheet && r2 < 9.0 * sigma2) {
            let w = exp(-0.5 * r2 / sigma2);
            let targetOffset = select(vec3<f32>(0.0), rDiff, gv_u.tetCount > 0u);
            let pullPt = vec3<f32>(gv_u.grabTargetX, gv_u.grabTargetY, gv_u.grabTargetZ) + targetOffset;
            let pullDiff = pullPt - xi;
            let pullDist = length(pullDiff);
            let maxPullDisp = select(0.22, 0.35, gv_u.tetCount > 0u);
            let capScale = select(1.0, maxPullDisp / pullDist, pullDist > maxPullDisp);
            let kw = gv_u.grabStiffness * w * capScale;
            g -= kw * pullDiff;
            h00 += kw; h11 += kw; h22 += kw;
        }
    }

    // Interleaved [grad(3), P(6)] = 36 B contiguous per vertex (single cache line in S^p loops!)
    let gp = i * 9u;
    gv_gradP[gp + 0u] = g.x;
    gv_gradP[gp + 1u] = g.y;
    gv_gradP[gp + 2u] = g.z;
    gv_gradP[gp + 3u] = h00;
    gv_gradP[gp + 4u] = h11;
    gv_gradP[gp + 5u] = h22;
    gv_gradP[gp + 6u] = h01;
    gv_gradP[gp + 7u] = h02;
    gv_gradP[gp + 8u] = h12;
}

@compute @workgroup_size(64)
fn cb_gather_ve_tet(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let V = gv_u.vertexCount;
    if (i >= V) { return; }

    var g = vec3<f32>(0.0);
    var h00 = 0.0; var h11 = 0.0; var h22 = 0.0;
    var h01 = 0.0; var h02 = 0.0; var h12 = 0.0;

    let cOff = V + 1u;
    let begin = gv_elemCsr[i];
    let end = gv_elemCsr[i + 1u];
    for (var idx = begin; idx < end; idx = idx + 1u) {
        let co = gv_elemCsr[cOff + idx] * 6u;
        g.x += gv_cornerGH[co + 0u];
        g.y += gv_cornerGH[co + 1u];
        g.z += gv_cornerGH[co + 2u];
        let vx = gv_cornerGH[co + 3u];
        let vy = gv_cornerGH[co + 4u];
        let vz = gv_cornerGH[co + 5u];
        h00 += vx * vx;
        h11 += vy * vy;
        h22 += vz * vz;
        h01 += vx * vy;
        h02 += vx * vz;
        h12 += vy * vz;
    }
    finishVertexEnergy(i, g, h00, h11, h22, h01, h02, h12);
}

@group(0) @binding(1) var<storage, read> gv_shellInc: array<u32>;
@group(0) @binding(2) var<storage, read_write> gv_scalars: SimScalars;

fn gv_readX(idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(gv_x[o], gv_x[o + 1u], gv_x[o + 2u]);
}

// Fused per-vertex shell elasticity (triangles + hinges) + contact gather + vertex energy!
// Eliminates pElasticity dispatch, 704 KB cornerGradBuf round trip, and all elastic atomics!
@compute @workgroup_size(64)
fn cb_gather_ve_shell(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i == 0u) {
        // Reset contact contrib counter for the next iteration (bp_prepare_step resets before iter 0)
        atomicStore(&gv_scalars.contribCount, 0u);
    }
    let V = gv_u.vertexCount;
    if (i >= V) { return; }

    let xi = gv_readX(i);
    var g = vec3<f32>(0.0);

    let hingeWScale = bitcast<f32>(gv_shellInc[0u]);
    let totalTriInc = gv_shellInc[1u];
    let totalH0Inc = gv_shellInc[2u];
    let offTriPtr = 4u;
    let offH0Ptr = offTriPtr + (V + 1u);
    let offH1Ptr = offH0Ptr + (V + 1u);
    let offTris = offH1Ptr + (V + 1u);
    let offH0 = offTris + totalTriInc * 5u;
    let offH1 = offH0 + totalH0Inc * 2u;

    // 1. Incident triangles (pre-rotated corner 0 + QR-rotated material frame so d01 == 0!)
    let tBeg = gv_shellInc[offTriPtr + i];
    let tEnd = gv_shellInc[offTriPtr + i + 1u];
    let lam = gv_u.lam;
    let mu = gv_u.mu;
    for (var t = tBeg; t < tEnd; t = t + 1u) {
        let o = offTris + t * 5u;
        let v12 = gv_shellInc[o + 0u];
        let v1 = v12 & 0xFFFFu;
        let v2 = v12 >> 16u;
        let weight = bitcast<f32>(gv_shellInc[o + 1u]);
        let d00 = bitcast<f32>(gv_shellInc[o + 2u]);
        let d10 = bitcast<f32>(gv_shellInc[o + 3u]);
        let d11 = bitcast<f32>(gv_shellInc[o + 4u]);

        let e1 = gv_readX(v1) - xi;
        let e2 = gv_readX(v2) - xi;
        let f0 = e1 * d00;
        let f1 = e1 * d10 + e2 * d11;
        let normal = cross(f0, f1);
        let ratio = max(length(normal), 1.0e-10);
        let pressure = (lam * (ratio - 1.0) - mu) / ratio;
        let p0 = mu * f0 + pressure * cross(f1, normal);
        let p1 = mu * f1 + pressure * cross(normal, f0);
        g -= weight * (p0 * d00 + p1 * (d10 + d11));
    }

    // 2a. Incident wing hinges (role 0: i == x0, closed-form Bridson gradient = -(w*theta*el/al^2)*first)
    let h0Beg = gv_shellInc[offH0Ptr + i];
    let h0End = gv_shellInc[offH0Ptr + i + 1u];
    for (var h = h0Beg; h < h0End; h = h + 1u) {
        let o = offH0 + h * 2u;
        let w0 = gv_shellInc[o + 0u];
        let w1 = gv_shellInc[o + 1u];
        let x1 = gv_readX(w0 & 0xFFFFu);
        let x2 = gv_readX(w0 >> 16u);
        let x3 = gv_readX(w1 & 0xFFFFu);
        let weight = f32(w1 >> 16u) * hingeWScale;

        let first = cross(x2 - xi, x3 - xi);
        let second = cross(x3 - x1, x2 - x1);
        let edge = x3 - x2;
        let al2 = dot(first, first);
        let bl2 = dot(second, second);
        let el2 = dot(edge, edge);
        if (min(al2, min(bl2, el2)) >= 1.0e-12) {
            let invEl = inverseSqrt(el2);
            let theta = atan2(dot(edge, cross(first, second)) * invEl, dot(first, second));
            g -= ((weight * theta * el2 * invEl) / al2) * first;
        }
    }

    // 2b. Incident edge hinges (role 1: i == x2, closed-form Bridson gradient, ge == 0!)
    let h1Beg = gv_shellInc[offH1Ptr + i];
    let h1End = gv_shellInc[offH1Ptr + i + 1u];
    for (var h = h1Beg; h < h1End; h = h + 1u) {
        let o = offH1 + h * 2u;
        let w0 = gv_shellInc[o + 0u];
        let w1 = gv_shellInc[o + 1u];
        let x0 = gv_readX(w0 & 0xFFFFu);
        let x1 = gv_readX(w0 >> 16u);
        let x3 = gv_readX(w1 & 0xFFFFu);
        let weight = f32(w1 >> 16u) * hingeWScale;

        let b = x3 - x0;
        let c = x3 - x1;
        let first = cross(xi - x0, b);
        let second = cross(c, xi - x1);
        let edge = x3 - xi;
        let al2 = dot(first, first);
        let bl2 = dot(second, second);
        let el2 = dot(edge, edge);
        if (min(al2, min(bl2, el2)) >= 1.0e-12) {
            let invEl = inverseSqrt(el2);
            let theta = atan2(dot(edge, cross(first, second)) * invEl, dot(first, second));
            let s = weight * theta * invEl;
            g += first * (s * dot(b, edge) / al2) + second * (s * dot(c, edge) / bl2);
        }
    }

    finishVertexEnergy(i, g, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
}

// =========================================================================
// 4. Diagnostic-Only RMS Partial (only dispatched on HUD readback frames!)
// =========================================================================

@group(0) @binding(0) var<uniform> rp_u: SimUniforms;
@group(0) @binding(1) var<storage, read> rp_grad: array<f32>;
@group(0) @binding(2) var<storage, read_write> rp_rmsPartial: array<vec2<f32>>;

var<workgroup> ve_rmsScratch: array<f32, 64>;

@compute @workgroup_size(64)
fn cb_rms_partial(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) group: vec3<u32>
) {
    let i = gid.x;
    var g = vec3<f32>(0.0);
    if (i < rp_u.vertexCount) {
        let o = i * 9u;
        g = vec3<f32>(rp_grad[o], rp_grad[o + 1u], rp_grad[o + 2u]);
    }
    ve_rmsScratch[lane] = max(abs(g.x), max(abs(g.y), abs(g.z)));
    workgroupBarrier();
    for (var k = 32u; k > 0u; k /= 2u) {
        if (lane < k) { ve_rmsScratch[lane] = max(ve_rmsScratch[lane], ve_rmsScratch[lane + k]); }
        workgroupBarrier();
    }
    let peak = workgroupUniformLoad(&ve_rmsScratch[0]);
    let scaled = g / max(peak, 1.17549435e-38);
    ve_rmsScratch[lane] = dot(scaled, scaled);
    workgroupBarrier();
    for (var k = 32u; k > 0u; k /= 2u) {
        if (lane < k) { ve_rmsScratch[lane] += ve_rmsScratch[lane + k]; }
        workgroupBarrier();
    }
    if (lane == 0u) {
        rp_rmsPartial[group.x] = vec2<f32>(peak, ve_rmsScratch[0]);
    }
}

// =========================================================================
// 5. Shared Workgroup Reduction Helpers (64-Wide: Subgroup or Tree Fallback)
// =========================================================================

var<workgroup> rd_r0: array<vec4<f32>, 112>;
var<workgroup> rd_r1: array<vec4<f32>, 112>;
var<workgroup> rd_r2: array<vec4<f32>, 112>;
var<workgroup> rd_lim_smem: u32;

struct Red12 { a: vec4<f32>, b: vec4<f32>, c: vec4<f32> };

// @SUBGROUP_FALLBACK_START
fn wg_sum8(lid: u32, _sgLane: u32, _sgSize: u32, _slotOff: u32, v0: vec4<f32>, v1: vec4<f32>) -> array<vec4<f32>, 2> {
    rd_r0[lid] = v0;
    rd_r1[lid] = v1;
    workgroupBarrier();
    if (lid < 32u) { rd_r0[lid] += rd_r0[lid + 32u]; rd_r1[lid] += rd_r1[lid + 32u]; }
    workgroupBarrier();
    if (lid < 16u) { rd_r0[lid] += rd_r0[lid + 16u]; rd_r1[lid] += rd_r1[lid + 16u]; }
    workgroupBarrier();
    if (lid < 8u)  { rd_r0[lid] += rd_r0[lid + 8u];  rd_r1[lid] += rd_r1[lid + 8u]; }
    workgroupBarrier();
    if (lid < 4u)  { rd_r0[lid] += rd_r0[lid + 4u];  rd_r1[lid] += rd_r1[lid + 4u]; }
    workgroupBarrier();
    if (lid < 2u)  { rd_r0[lid] += rd_r0[lid + 2u];  rd_r1[lid] += rd_r1[lid + 2u]; }
    workgroupBarrier();
    let res = array<vec4<f32>, 2>(rd_r0[0] + rd_r0[1], rd_r1[0] + rd_r1[1]);
    workgroupBarrier();
    return res;
}

fn wg_sum12(lid: u32, _sgLane: u32, _sgSize: u32, _slotOff: u32, v0: vec4<f32>, v1: vec4<f32>, v2: vec4<f32>) -> Red12 {
    rd_r0[lid] = v0;
    rd_r1[lid] = v1;
    rd_r2[lid] = v2;
    workgroupBarrier();
    if (lid < 32u) { rd_r0[lid] += rd_r0[lid + 32u]; rd_r1[lid] += rd_r1[lid + 32u]; rd_r2[lid] += rd_r2[lid + 32u]; }
    workgroupBarrier();
    if (lid < 16u) { rd_r0[lid] += rd_r0[lid + 16u]; rd_r1[lid] += rd_r1[lid + 16u]; rd_r2[lid] += rd_r2[lid + 16u]; }
    workgroupBarrier();
    if (lid < 8u)  { rd_r0[lid] += rd_r0[lid + 8u];  rd_r1[lid] += rd_r1[lid + 8u];  rd_r2[lid] += rd_r2[lid + 8u]; }
    workgroupBarrier();
    if (lid < 4u)  { rd_r0[lid] += rd_r0[lid + 4u];  rd_r1[lid] += rd_r1[lid + 4u];  rd_r2[lid] += rd_r2[lid + 4u]; }
    workgroupBarrier();
    if (lid < 2u)  { rd_r0[lid] += rd_r0[lid + 2u];  rd_r1[lid] += rd_r1[lid + 2u];  rd_r2[lid] += rd_r2[lid + 2u]; }
    workgroupBarrier();
    let res = Red12(rd_r0[0] + rd_r0[1], rd_r1[0] + rd_r1[1], rd_r2[0] + rd_r2[1]);
    workgroupBarrier();
    return res;
}
// @SUBGROUP_VARIANT_START
/*
fn wg_sum8(lid: u32, sgLane: u32, sgSize: u32, slotOff: u32, v0: vec4<f32>, v1: vec4<f32>) -> array<vec4<f32>, 2> {
    let s0 = subgroupAdd(v0);
    let s1 = subgroupAdd(v1);
    if (sgLane == 0u) {
        let sgIdx = slotOff + (lid / sgSize);
        rd_r0[sgIdx] = s0;
        rd_r1[sgIdx] = s1;
    }
    workgroupBarrier();
    var out0 = vec4<f32>(0.0);
    var out1 = vec4<f32>(0.0);
    if (lid == 0u) {
        let nSg = max(1u, 64u / sgSize);
        for (var s = 0u; s < nSg; s = s + 1u) {
            out0 += rd_r0[slotOff + s];
            out1 += rd_r1[slotOff + s];
        }
    }
    return array<vec4<f32>, 2>(out0, out1);
}

fn wg_sum12(lid: u32, sgLane: u32, sgSize: u32, slotOff: u32, v0: vec4<f32>, v1: vec4<f32>, v2: vec4<f32>) -> Red12 {
    let s0 = subgroupAdd(v0);
    let s1 = subgroupAdd(v1);
    let s2 = subgroupAdd(v2);
    if (sgLane == 0u) {
        let sgIdx = slotOff + (lid / sgSize);
        rd_r0[sgIdx] = s0;
        rd_r1[sgIdx] = s1;
        rd_r2[sgIdx] = s2;
    }
    workgroupBarrier();
    var out0 = vec4<f32>(0.0);
    var out1 = vec4<f32>(0.0);
    var out2 = vec4<f32>(0.0);
    if (lid == 0u) {
        let nSg = max(1u, 64u / sgSize);
        for (var s = 0u; s < nSg; s = s + 1u) {
            out0 += rd_r0[slotOff + s];
            out1 += rd_r1[slotOff + s];
            out2 += rd_r2[slotOff + s];
        }
    }
    return Red12(out0, out1, out2);
}
*/
// @SUBGROUP_END

fn rd_v3(buf: ptr<storage, array<f32>, read>, idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(buf[o], buf[o + 1u], buf[o + 2u]);
}

// =========================================================================
// 7. L-BFGS Finish + 6x6 Compact Solve (64-wide, active-slot reduction only)
// =========================================================================

@group(0) @binding(0) var<uniform> fs_p: LbfgsParams;
@group(0) @binding(1) var<storage, read> fs_partials: array<f32>;
@group(0) @binding(2) var<storage, read_write> fs_state: array<u32>;

var<workgroup> fs_psmem: array<f32, 256>;
var<workgroup> fs_wf: array<f32, 64>;
var<workgroup> fs_sf: array<f32, 36>;
var<workgroup> fs_R: array<f32, 36>;
var<workgroup> fs_MY: array<f32, 36>;
var<workgroup> fs_uv: array<f32, 6>;
var<workgroup> fs_vv: array<f32, 6>;
var<workgroup> fs_dv: array<f32, 6>;
var<workgroup> fs_wv: array<f32, 6>;
var<workgroup> fs_myw: array<f32, 6>;
var<workgroup> fs_csv: array<f32, 6>;
var<workgroup> fs_ord: array<u32, 6>;
var<workgroup> fs_cnt: u32;
var<workgroup> fs_stepScale: f32;
var<workgroup> fs_gamma: f32;
var<workgroup> fs_ok: u32;

fn st_get_i32(idx: u32) -> i32 { return bitcast<i32>(fs_state[ST_SI + idx]); }
fn st_set_i32(idx: u32, v: i32) { fs_state[ST_SI + idx] = bitcast<u32>(v); }
fn st_get_sf(idx: u32) -> f32 { return bitcast<f32>(fs_state[ST_SF + idx]); }
fn st_set_sf(idx: u32, v: f32) { fs_state[ST_SF + idx] = bitcast<u32>(v); }
fn st_set_c(idx: u32, v: f32) { fs_state[ST_COEFFS + idx] = bitcast<u32>(v); }

fn fs_slot_active(slot: u32, lim: u32) -> bool {
    if (slot < 7u) { return true; }
    if (slot < 13u) { return (slot - 7u) < lim; }
    if (slot < 19u) { return (slot - 13u) < lim; }
    if (slot < 25u) { return (slot - 19u) < lim; }
    if (slot < 31u) { return (slot - 25u) < lim; }
    if (slot < 37u) { return (slot - 31u) < lim; }
    return slot < (37u + (lim * (lim + 1u)) / 2u);
}

@compute @workgroup_size(256)
fn cblbfgs_finish_solve(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    let slot = lid & 63u;
    let grp = lid >> 6u; // 0..3: 4 threads cooperate per reduction slot
    let lim = min(6u, u32(max(st_get_i32(1u), 0)));

    var sum = 0.0;
    if (slot < 58u && fs_slot_active(slot, lim)) {
        let nb = fs_p.nBlocks;
        for (var b = grp; b < nb; b = b + 4u) {
            sum += fs_partials[b * 64u + slot];
        }
    }
    fs_psmem[lid] = sum;
    if (lid < 36u) {
        fs_sf[lid] = st_get_sf(1u + lid);
    }
    workgroupBarrier();

    if (lid < 58u) {
        fs_wf[lid] = fs_psmem[lid] + fs_psmem[lid + 64u] + fs_psmem[lid + 128u] + fs_psmem[lid + 192u];
    }
    workgroupBarrier();

    if (lid == 0u) {
        for (var j = 0u; j < 12u; j = j + 1u) {
            st_set_c(j, 0.0);
        }
        let iter_in_step = st_get_i32(0u);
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

        let non_finite = (sy_new != sy_new) || (yPy_new != yPy_new) || (gPg != gPg)
                      || (abs(sy_new) > 1.0e35) || (abs(yPy_new) > 1.0e35) || (abs(gPg) > 1.0e35);
        let severe_overshoot = (gprev_s_new < 0.0) && (gs_new > fs_p.clearThresh * (-gprev_s_new));
        let contact_kink = (yPy_new > 1.0e-24) && (sy_new < 0.15 * yPy_new);

        if (non_finite || sy_new <= 0.0 || severe_overshoot || contact_kink) {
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
                    let vCol = fs_wf[7u + j];
                    let vRow = fs_wf[13u + j];
                    fs_sf[j * 6u + ws] = vCol;
                    fs_sf[ws * 6u + j] = vRow;
                    st_set_sf(1u + j * 6u + ws, vCol);
                    st_set_sf(1u + ws * 6u + j, vRow);
                }
                fs_sf[ws * 6u + ws] = sy_new;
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

        let next_iter = iter_in_step + 1;
        let is_last = next_iter >= i32(fs_p.maxIter);
        st_set_i32(0u, next_iter);
        st_set_i32(1u, i32(cnt));
        st_set_i32(8u, write_slot);
        st_set_i32(9u, select(0, 1, is_last));
        st_set_sf(0u, step_scale);
        fs_cnt = cnt;
        fs_stepScale = step_scale;

        if (cnt == 0u) {
            st_set_c(12u, fs_p.alpha0);
            st_set_c(13u, -step_scale);
        } else {
            for (var a = 0u; a < cnt; a = a + 1u) {
                fs_ord[a] = u32(st_get_i32(2u + a));
            }
        }
    }

    let cnt = workgroupUniformLoad(&fs_cnt);
    if (cnt == 0u) { return; }

    // Parallel 6x6 R and MY assembly in workgroup SRAM (zero register spills)
    if (lid < 36u) {
        let a = lid / 6u;
        let b = lid % 6u;
        if (a < cnt && b < cnt) {
            let sa = fs_ord[a];
            let sb = fs_ord[b];
            fs_R[lid] = select(0.0, fs_sf[sa * 6u + sb], a <= b);
            fs_MY[lid] = fs_wf[upper_tri_idx(sa, sb)];
        }
    }
    if (lid < cnt) {
        let sa = fs_ord[lid];
        fs_uv[lid] = fs_wf[25u + sa];
        fs_vv[lid] = fs_wf[31u + sa];
        fs_dv[lid] = fs_sf[sa * 6u + sa];
    }
    workgroupBarrier();

    if (lid == 0u) {
        let last = cnt - 1u;
        fs_gamma = clamp(fs_dv[last] / max(fs_MY[last * 6u + last], 1.0e-24), 0.1, fs_p.gammaMax);
        var ok = 1u;
        for (var ii = 0u; ii < cnt; ii = ii + 1u) {
            let a = cnt - 1u - ii;
            var rhs = fs_uv[a];
            for (var b = a + 1u; b < cnt; b = b + 1u) {
                rhs -= fs_R[a * 6u + b] * fs_wv[b];
            }
            let diag = fs_R[a * 6u + a];
            if (abs(diag) <= 1.0e-30) { ok = 0u; fs_wv[a] = 0.0; }
            else { fs_wv[a] = rhs / diag; }
        }
        fs_ok = ok;
    }
    workgroupBarrier();

    // Parallel MY * w matvec (1 thread per row)
    if (lid < cnt) {
        var my_w = 0.0;
        let row = lid * 6u;
        for (var b = 0u; b < cnt; b = b + 1u) {
            my_w += fs_MY[row + b] * fs_wv[b];
        }
        fs_myw[lid] = my_w;
    }
    workgroupBarrier();

    if (lid == 0u) {
        let gamma = fs_gamma;
        let step_scale = fs_stepScale;
        let gPg = fs_wf[5];
        var ok = fs_ok != 0u;
        for (var a = 0u; a < cnt; a = a + 1u) {
            var rhs = fs_dv[a] * fs_wv[a] + gamma * (fs_myw[a] - fs_vv[a]);
            for (var b = 0u; b < a; b = b + 1u) {
                rhs -= fs_R[b * 6u + a] * fs_csv[b];
            }
            let diag = fs_R[a * 6u + a];
            if (abs(diag) <= 1.0e-30) { ok = false; fs_csv[a] = 0.0; }
            else { fs_csv[a] = rhs / diag; }
        }

        var v_dot_w = 0.0;
        var u_dot_cs = 0.0;
        var max_r = 0.0;
        let inv_sq_gPg = inverseSqrt(max(gPg, 1.0e-30));
        for (var a = 0u; a < cnt; a = a + 1u) {
            v_dot_w += fs_vv[a] * fs_wv[a];
            u_dot_cs += fs_uv[a] * fs_csv[a];
            let sq_d = sqrt(max(fs_dv[a], 1.0e-30)) * inv_sq_gPg;
            max_r = max(max_r, max(abs(fs_csv[a]) * sq_d, abs(fs_wv[a]) * sq_d));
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
                let sa = fs_ord[a];
                st_set_c(sa, fs_csv[a]);
                st_set_c(6u + sa, -fs_wv[a]);
            }
            st_set_c(12u, gamma);
            st_set_c(13u, -step_scale);
        }
    }
}

fn ap_ldV3_ro(buf: ptr<storage, array<f32>, read>, idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(buf[o], buf[o + 1u], buf[o + 2u]);
}

fn ap_stV3(buf: ptr<storage, array<f32>, read_write>, idx: u32, v: vec3<f32>) {
    let o = idx * 3u;
    buf[o] = v.x;
    buf[o + 1u] = v.y;
    buf[o + 2u] = v.z;
}

// =========================================================================
// 9. Two-Level Additive SPD Preconditioner via Packed Static S^p CSR
//    M^{-1} = c0 * P^{-1} + c1 * S^p * (S^p P)^{-1} * S^p
//    s2Csr layout (u32):   [rowPtr(V+1), packed (col: u16 | wU16 << 16) * nnz]
//    gradP layout (f32):   per-vertex [grad(3), P(6)] (36 B contiguous)
//    invGTil layout (f32): per-vertex [gTil(3), 0, P^{-1}(6), (S^p P)^{-1}(6)] (64 B cache line)
//    vecs layout (f32):    block 0 = [xprev, gprev, gTilPrev]; blocks 1..6 = [s, y, yTil] (36 B/vert)
// =========================================================================

// Fused final S^p smooth + combine with local/history disp + trust cap + non-atomic frac=1!
@group(0) @binding(0) var<uniform> sp_p: TwoLevelParams;
@group(0) @binding(1) var<storage, read> sp_s2Csr: array<u32>;
@group(0) @binding(2) var<storage, read> sp_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> sp_disp: array<f32>;
@group(0) @binding(4) var<storage, read_write> sp_frac: array<u32>;

@compute @workgroup_size(64)
fn cb_tl_smooth2_post(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let V = sp_p.V;
    if (i >= V) { return; }

    var acc = vec3<f32>(0.0);
    let beg = sp_s2Csr[i];
    let end = sp_s2Csr[i + 1u];
    let entryBase = V + 1u;
    for (var k = beg; k < end; k = k + 1u) {
        let entry = sp_s2Csr[entryBase + k];
        let j = entry & 0xFFFFu;
        let wij = unpack2x16unorm(entry).y;
        let jo = j * 3u;
        acc += wij * vec3<f32>(sp_in[jo], sp_in[jo + 1u], sp_in[jo + 2u]);
    }

    let o = i * 3u;
    var u = acc + vec3<f32>(sp_disp[o], sp_disp[o + 1u], sp_disp[o + 2u]);
    let mvd = sp_p.maxVertDisp;
    if (mvd > 0.0) {
        let u2 = dot(u, u);
        if (u2 > mvd * mvd) {
            u *= mvd * inverseSqrt(u2);
        }
    }
    sp_disp[o] = u.x; sp_disp[o + 1u] = u.y; sp_disp[o + 2u] = u.z;
    sp_frac[i] = bitcast<u32>(1.0f);
}

// Fused Iter-0: S^p(g, P) + inv_sym3 + save xprev/gprev/gTil_prev + iter0 pre (7 storage bufs!)
@group(0) @binding(0) var<uniform> e0_u: SimUniforms;
@group(0) @binding(1) var<uniform> e0_p: LbfgsParams;
@group(0) @binding(2) var<uniform> e0_tl: TwoLevelParams;
@group(0) @binding(3) var<storage, read> e0_s2Csr: array<u32>;
@group(0) @binding(4) var<storage, read> e0_cand: array<f32>;
@group(0) @binding(5) var<storage, read> e0_gradP: array<f32>;
@group(0) @binding(6) var<storage, read_write> e0_vecs: array<f32>;
@group(0) @binding(7) var<storage, read_write> e0_state: array<u32>;
@group(0) @binding(8) var<storage, read_write> e0_zOut: array<f32>;
@group(0) @binding(9) var<storage, read_write> e0_scOut: array<f32>;

@compute @workgroup_size(64)
fn cb_tl_iter0_fused(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i == 0u) {
        e0_state[ST_SI + 0u] = bitcast<u32>(1i);
        e0_state[ST_SI + 1u] = bitcast<u32>(0i);
        e0_state[ST_SI + 8u] = bitcast<u32>(-1i);
        e0_state[ST_SI + 9u] = bitcast<u32>(0i);
        e0_state[ST_SF + 0u] = bitcast<u32>(1.0f);
    }
    let V = e0_u.vertexCount;
    if (i >= V) { return; }

    var gti = vec3<f32>(0.0);
    var hti = Sym3(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let beg = e0_s2Csr[i];
    let end = e0_s2Csr[i + 1u];
    let entryBase = V + 1u;
    for (var k = beg; k < end; k = k + 1u) {
        let entry = e0_s2Csr[entryBase + k];
        let j = entry & 0xFFFFu;
        let wij = unpack2x16unorm(entry).y;
        let gp = j * 9u;
        gti += wij * vec3<f32>(e0_gradP[gp + 0u], e0_gradP[gp + 1u], e0_gradP[gp + 2u]);
        hti.h00 += wij * e0_gradP[gp + 3u]; hti.h11 += wij * e0_gradP[gp + 4u]; hti.h22 += wij * e0_gradP[gp + 5u];
        hti.h01 += wij * e0_gradP[gp + 6u]; hti.h02 += wij * e0_gradP[gp + 7u]; hti.h12 += wij * e0_gradP[gp + 8u];
    }

    let o = i * 3u;
    let xi = vec3<f32>(e0_cand[o], e0_cand[o + 1u], e0_cand[o + 2u]);
    let gpi = i * 9u;
    let gi = vec3<f32>(e0_gradP[gpi + 0u], e0_gradP[gpi + 1u], e0_gradP[gpi + 2u]);
    let hi = Sym3(
        e0_gradP[gpi + 3u], e0_gradP[gpi + 4u], e0_gradP[gpi + 5u],
        e0_gradP[gpi + 6u], e0_gradP[gpi + 7u], e0_gradP[gpi + 8u],
    );

    // Interleaved prev block: [xprev(3), gprev(3), gTilPrev(3)] = 36 B contiguous
    e0_vecs[gpi + 0u] = xi.x;  e0_vecs[gpi + 1u] = xi.y;  e0_vecs[gpi + 2u] = xi.z;
    e0_vecs[gpi + 3u] = gi.x;  e0_vecs[gpi + 4u] = gi.y;  e0_vecs[gpi + 5u] = gi.z;
    e0_vecs[gpi + 6u] = gti.x; e0_vecs[gpi + 7u] = gti.y; e0_vecs[gpi + 8u] = gti.z;

    let inv = inv_sym3(hi);
    let invTil = inv_sym3(hti);
    let z = mul_sym3(invTil, gti) * (-e0_p.alpha0 * e0_tl.c1);
    let loc = mul_sym3(inv, gi) * (-e0_p.alpha0 * e0_tl.c0);
    e0_zOut[o] = z.x; e0_zOut[o + 1u] = z.y; e0_zOut[o + 2u] = z.z;
    e0_scOut[o] = loc.x; e0_scOut[o + 1u] = loc.y; e0_scOut[o + 2u] = loc.z;
}

// Fused S^p(g, P) + pre-invert P^{-1} & (S^p P)^{-1} + 64-wide L-BFGS reduce (7 storage bufs!)
@group(0) @binding(0) var<uniform> er_u: SimUniforms;
@group(0) @binding(1) var<uniform> er_tl: TwoLevelParams;
@group(0) @binding(2) var<storage, read> er_s2Csr: array<u32>;
@group(0) @binding(3) var<storage, read> er_cand: array<f32>;
@group(0) @binding(4) var<storage, read> er_gradP: array<f32>;
@group(0) @binding(5) var<storage, read_write> er_invGTil: array<f32>;
@group(0) @binding(6) var<storage, read> er_vecs: array<f32>;
@group(0) @binding(7) var<storage, read> er_state: array<u32>;
@group(0) @binding(8) var<storage, read_write> er_partials: array<f32>;

@compute @workgroup_size(64)
fn cb_tl_smooth2_reduce(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    // @SUBGROUP_FALLBACK_START
    // @SUBGROUP_VARIANT_START
    /* @builtin(subgroup_invocation_id) sgLane: u32,
       @builtin(subgroup_size) sgSize: u32, */
    // @SUBGROUP_END
) {
    // @SUBGROUP_FALLBACK_START
    let sgLane = 0u; let sgSize = 64u;
    // @SUBGROUP_VARIANT_START
    /* */
    // @SUBGROUP_END
    let lid = lid_v.x;
    let i = wgid.x * 64u + lid;
    let V = er_u.vertexCount;
    let valid = i < V;
    let base = wgid.x * 64u;
    let c0 = er_tl.c0;
    let c1 = er_tl.c1;

    if (lid == 0u) {
        let cnt = u32(max(bitcast<i32>(er_state[ST_SI + 1u]), 0));
        rd_lim_smem = min(6u, cnt);
    }
    let lim = workgroupUniformLoad(&rd_lim_smem);

    var gi = vec3<f32>(0.0);
    var gti = vec3<f32>(0.0);
    var sn = vec3<f32>(0.0);
    var gp = vec3<f32>(0.0);
    var yn = vec3<f32>(0.0);
    var ytn = vec3<f32>(0.0);
    var pg = vec3<f32>(0.0);
    var pgt = vec3<f32>(0.0);
    var ms = vec3<f32>(0.0);
    var pyn = vec3<f32>(0.0);
    var pytn = vec3<f32>(0.0);
    var inv = Sym3(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    var invTil = Sym3(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

    if (valid) {
        var hti = Sym3(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let beg = er_s2Csr[i];
        let end = er_s2Csr[i + 1u];
        let entryBase = V + 1u;
        for (var k = beg; k < end; k = k + 1u) {
            let entry = er_s2Csr[entryBase + k];
            let j = entry & 0xFFFFu;
            let wij = unpack2x16unorm(entry).y;
            let gpj = j * 9u;
            gti += wij * vec3<f32>(er_gradP[gpj + 0u], er_gradP[gpj + 1u], er_gradP[gpj + 2u]);
            hti.h00 += wij * er_gradP[gpj + 3u]; hti.h11 += wij * er_gradP[gpj + 4u]; hti.h22 += wij * er_gradP[gpj + 5u];
            hti.h01 += wij * er_gradP[gpj + 6u]; hti.h02 += wij * er_gradP[gpj + 7u]; hti.h12 += wij * er_gradP[gpj + 8u];
        }

        let gpi = i * 9u;
        gi = vec3<f32>(er_gradP[gpi + 0u], er_gradP[gpi + 1u], er_gradP[gpi + 2u]);
        let hi = Sym3(
            er_gradP[gpi + 3u], er_gradP[gpi + 4u], er_gradP[gpi + 5u],
            er_gradP[gpi + 6u], er_gradP[gpi + 7u], er_gradP[gpi + 8u],
        );
        inv = inv_sym3(hi);
        invTil = inv_sym3(hti);

        // Single 64-byte cache line write: [gTil(3), 0, P^{-1}(6), (S^p P)^{-1}(6)]
        let io = i * 16u;
        er_invGTil[io + 0u] = gti.x;     er_invGTil[io + 1u] = gti.y;     er_invGTil[io + 2u] = gti.z;     er_invGTil[io + 3u] = 0.0;
        er_invGTil[io + 4u] = inv.h00;   er_invGTil[io + 5u] = inv.h11;   er_invGTil[io + 6u] = inv.h22;   er_invGTil[io + 7u] = inv.h01;
        er_invGTil[io + 8u] = inv.h02;   er_invGTil[io + 9u] = inv.h12;   er_invGTil[io + 10u] = invTil.h00; er_invGTil[io + 11u] = invTil.h11;
        er_invGTil[io + 12u] = invTil.h22; er_invGTil[io + 13u] = invTil.h01; er_invGTil[io + 14u] = invTil.h02; er_invGTil[io + 15u] = invTil.h12;

        let xi = rd_v3(&er_cand, i);
        // Contiguous 36B read of prev block [xprev, gprev, gTilPrev]
        sn = xi - vec3<f32>(er_vecs[gpi + 0u], er_vecs[gpi + 1u], er_vecs[gpi + 2u]);
        gp = vec3<f32>(er_vecs[gpi + 3u], er_vecs[gpi + 4u], er_vecs[gpi + 5u]);
        yn = gi - gp;
        ytn = gti - vec3<f32>(er_vecs[gpi + 6u], er_vecs[gpi + 7u], er_vecs[gpi + 8u]);

        pg = mul_sym3(inv, gi);
        pgt = mul_sym3(invTil, gti);
        ms = mul_sym3(hi, sn);
        pyn = mul_sym3(inv, yn);
        pytn = mul_sym3(invTil, ytn);
    }

    let c = wg_sum8(
        lid, sgLane, sgSize, 0u,
        vec4<f32>(dot(sn, yn), dot(sn, ms), c0 * dot(yn, pyn) + c1 * dot(ytn, pytn), dot(gi, sn)),
        vec4<f32>(dot(gp, sn), c0 * dot(gi, pg) + c1 * dot(gti, pgt), c0 * dot(yn, pg) + c1 * dot(ytn, pgt), 0.0),
    );
    if (lid == 0u) {
        er_partials[base + 0u] = c[0].x;
        er_partials[base + 1u] = c[0].y;
        er_partials[base + 2u] = c[0].z;
        er_partials[base + 3u] = c[0].w;
        er_partials[base + 4u] = c[1].x;
        er_partials[base + 5u] = c[1].y;
        er_partials[base + 6u] = c[1].z;
    }

    var y0 = vec3<f32>(0.0); var yt0 = vec3<f32>(0.0);
    var y1 = vec3<f32>(0.0); var yt1 = vec3<f32>(0.0);
    var y2 = vec3<f32>(0.0); var yt2 = vec3<f32>(0.0);
    var y3 = vec3<f32>(0.0); var yt3 = vec3<f32>(0.0);
    var y4 = vec3<f32>(0.0); var yt4 = vec3<f32>(0.0);

    if (lim > 0u) {
        var v0 = vec4<f32>(0.0); var v1 = vec4<f32>(0.0);
        if (valid) {
            let bo = (V + i) * 9u;
            let sa = vec3<f32>(er_vecs[bo + 0u], er_vecs[bo + 1u], er_vecs[bo + 2u]);
            y0     = vec3<f32>(er_vecs[bo + 3u], er_vecs[bo + 4u], er_vecs[bo + 5u]);
            yt0    = vec3<f32>(er_vecs[bo + 6u], er_vecs[bo + 7u], er_vecs[bo + 8u]);
            let pya = mul_sym3(inv, y0);
            let pyta = mul_sym3(invTil, yt0);
            v0 = vec4<f32>(dot(sa, yn), dot(sn, y0), c0 * dot(y0, pyn) + c1 * dot(yt0, pytn), dot(sa, gi));
            v1 = vec4<f32>(c0 * dot(y0, pg) + c1 * dot(yt0, pgt), c0 * dot(y0, pya) + c1 * dot(yt0, pyta), 0.0, 0.0);
        }
        let r = wg_sum8(lid, sgLane, sgSize, 16u, v0, v1);
        if (lid == 0u) {
            er_partials[base + 7u] = r[0].x;
            er_partials[base + 13u] = r[0].y;
            er_partials[base + 19u] = r[0].z;
            er_partials[base + 25u] = r[0].w;
            er_partials[base + 31u] = r[1].x;
            er_partials[base + upper_tri_idx(0u, 0u)] = r[1].y;
        }
    }
    if (lim > 1u) {
        var v0 = vec4<f32>(0.0); var v1 = vec4<f32>(0.0);
        if (valid) {
            let bo = (2u * V + i) * 9u;
            let sa = vec3<f32>(er_vecs[bo + 0u], er_vecs[bo + 1u], er_vecs[bo + 2u]);
            y1     = vec3<f32>(er_vecs[bo + 3u], er_vecs[bo + 4u], er_vecs[bo + 5u]);
            yt1    = vec3<f32>(er_vecs[bo + 6u], er_vecs[bo + 7u], er_vecs[bo + 8u]);
            let pya = mul_sym3(inv, y1);
            let pyta = mul_sym3(invTil, yt1);
            v0 = vec4<f32>(dot(sa, yn), dot(sn, y1), c0 * dot(y1, pyn) + c1 * dot(yt1, pytn), dot(sa, gi));
            v1 = vec4<f32>(
                c0 * dot(y1, pg) + c1 * dot(yt1, pgt),
                c0 * dot(y1, pya) + c1 * dot(yt1, pyta),
                c0 * dot(y0, pya) + c1 * dot(yt0, pyta),
                0.0,
            );
        }
        let r = wg_sum8(lid, sgLane, sgSize, 32u, v0, v1);
        if (lid == 0u) {
            er_partials[base + 8u] = r[0].x;
            er_partials[base + 14u] = r[0].y;
            er_partials[base + 20u] = r[0].z;
            er_partials[base + 26u] = r[0].w;
            er_partials[base + 32u] = r[1].x;
            er_partials[base + upper_tri_idx(1u, 1u)] = r[1].y;
            er_partials[base + upper_tri_idx(0u, 1u)] = r[1].z;
        }
    }
    if (lim > 2u) {
        var v0 = vec4<f32>(0.0); var v1 = vec4<f32>(0.0);
        if (valid) {
            let bo = (3u * V + i) * 9u;
            let sa = vec3<f32>(er_vecs[bo + 0u], er_vecs[bo + 1u], er_vecs[bo + 2u]);
            y2     = vec3<f32>(er_vecs[bo + 3u], er_vecs[bo + 4u], er_vecs[bo + 5u]);
            yt2    = vec3<f32>(er_vecs[bo + 6u], er_vecs[bo + 7u], er_vecs[bo + 8u]);
            let pya = mul_sym3(inv, y2);
            let pyta = mul_sym3(invTil, yt2);
            v0 = vec4<f32>(dot(sa, yn), dot(sn, y2), c0 * dot(y2, pyn) + c1 * dot(yt2, pytn), dot(sa, gi));
            v1 = vec4<f32>(
                c0 * dot(y2, pg) + c1 * dot(yt2, pgt),
                c0 * dot(y2, pya) + c1 * dot(yt2, pyta),
                c0 * dot(y0, pya) + c1 * dot(yt0, pyta),
                c0 * dot(y1, pya) + c1 * dot(yt1, pyta),
            );
        }
        let r = wg_sum8(lid, sgLane, sgSize, 48u, v0, v1);
        if (lid == 0u) {
            er_partials[base + 9u] = r[0].x;
            er_partials[base + 15u] = r[0].y;
            er_partials[base + 21u] = r[0].z;
            er_partials[base + 27u] = r[0].w;
            er_partials[base + 33u] = r[1].x;
            er_partials[base + upper_tri_idx(2u, 2u)] = r[1].y;
            er_partials[base + upper_tri_idx(0u, 2u)] = r[1].z;
            er_partials[base + upper_tri_idx(1u, 2u)] = r[1].w;
        }
    }
    if (lim > 3u) {
        var v0 = vec4<f32>(0.0); var v1 = vec4<f32>(0.0); var v2 = vec4<f32>(0.0);
        if (valid) {
            let bo = (4u * V + i) * 9u;
            let sa = vec3<f32>(er_vecs[bo + 0u], er_vecs[bo + 1u], er_vecs[bo + 2u]);
            y3     = vec3<f32>(er_vecs[bo + 3u], er_vecs[bo + 4u], er_vecs[bo + 5u]);
            yt3    = vec3<f32>(er_vecs[bo + 6u], er_vecs[bo + 7u], er_vecs[bo + 8u]);
            let pya = mul_sym3(inv, y3);
            let pyta = mul_sym3(invTil, yt3);
            v0 = vec4<f32>(dot(sa, yn), dot(sn, y3), c0 * dot(y3, pyn) + c1 * dot(yt3, pytn), dot(sa, gi));
            v1 = vec4<f32>(
                c0 * dot(y3, pg) + c1 * dot(yt3, pgt),
                c0 * dot(y3, pya) + c1 * dot(yt3, pyta),
                c0 * dot(y0, pya) + c1 * dot(yt0, pyta),
                c0 * dot(y1, pya) + c1 * dot(yt1, pyta),
            );
            v2.x = c0 * dot(y2, pya) + c1 * dot(yt2, pyta);
        }
        let r = wg_sum12(lid, sgLane, sgSize, 64u, v0, v1, v2);
        if (lid == 0u) {
            er_partials[base + 10u] = r.a.x;
            er_partials[base + 16u] = r.a.y;
            er_partials[base + 22u] = r.a.z;
            er_partials[base + 28u] = r.a.w;
            er_partials[base + 34u] = r.b.x;
            er_partials[base + upper_tri_idx(3u, 3u)] = r.b.y;
            er_partials[base + upper_tri_idx(0u, 3u)] = r.b.z;
            er_partials[base + upper_tri_idx(1u, 3u)] = r.b.w;
            er_partials[base + upper_tri_idx(2u, 3u)] = r.c.x;
        }
    }
    if (lim > 4u) {
        var v0 = vec4<f32>(0.0); var v1 = vec4<f32>(0.0); var v2 = vec4<f32>(0.0);
        if (valid) {
            let bo = (5u * V + i) * 9u;
            let sa = vec3<f32>(er_vecs[bo + 0u], er_vecs[bo + 1u], er_vecs[bo + 2u]);
            y4     = vec3<f32>(er_vecs[bo + 3u], er_vecs[bo + 4u], er_vecs[bo + 5u]);
            yt4    = vec3<f32>(er_vecs[bo + 6u], er_vecs[bo + 7u], er_vecs[bo + 8u]);
            let pya = mul_sym3(inv, y4);
            let pyta = mul_sym3(invTil, yt4);
            v0 = vec4<f32>(dot(sa, yn), dot(sn, y4), c0 * dot(y4, pyn) + c1 * dot(yt4, pytn), dot(sa, gi));
            v1 = vec4<f32>(
                c0 * dot(y4, pg) + c1 * dot(yt4, pgt),
                c0 * dot(y4, pya) + c1 * dot(yt4, pyta),
                c0 * dot(y0, pya) + c1 * dot(yt0, pyta),
                c0 * dot(y1, pya) + c1 * dot(yt1, pyta),
            );
            v2 = vec4<f32>(c0 * dot(y2, pya) + c1 * dot(yt2, pyta), c0 * dot(y3, pya) + c1 * dot(yt3, pyta), 0.0, 0.0);
        }
        let r = wg_sum12(lid, sgLane, sgSize, 80u, v0, v1, v2);
        if (lid == 0u) {
            er_partials[base + 11u] = r.a.x;
            er_partials[base + 17u] = r.a.y;
            er_partials[base + 23u] = r.a.z;
            er_partials[base + 29u] = r.a.w;
            er_partials[base + 35u] = r.b.x;
            er_partials[base + upper_tri_idx(4u, 4u)] = r.b.y;
            er_partials[base + upper_tri_idx(0u, 4u)] = r.b.z;
            er_partials[base + upper_tri_idx(1u, 4u)] = r.b.w;
            er_partials[base + upper_tri_idx(2u, 4u)] = r.c.x;
            er_partials[base + upper_tri_idx(3u, 4u)] = r.c.y;
        }
    }
    if (lim > 5u) {
        var v0 = vec4<f32>(0.0); var v1 = vec4<f32>(0.0); var v2 = vec4<f32>(0.0);
        if (valid) {
            let bo = (6u * V + i) * 9u;
            let sa = vec3<f32>(er_vecs[bo + 0u], er_vecs[bo + 1u], er_vecs[bo + 2u]);
            let y5  = vec3<f32>(er_vecs[bo + 3u], er_vecs[bo + 4u], er_vecs[bo + 5u]);
            let yt5 = vec3<f32>(er_vecs[bo + 6u], er_vecs[bo + 7u], er_vecs[bo + 8u]);
            let pya = mul_sym3(inv, y5);
            let pyta = mul_sym3(invTil, yt5);
            v0 = vec4<f32>(dot(sa, yn), dot(sn, y5), c0 * dot(y5, pyn) + c1 * dot(yt5, pytn), dot(sa, gi));
            v1 = vec4<f32>(
                c0 * dot(y5, pg) + c1 * dot(yt5, pgt),
                c0 * dot(y5, pya) + c1 * dot(yt5, pyta),
                c0 * dot(y0, pya) + c1 * dot(yt0, pyta),
                c0 * dot(y1, pya) + c1 * dot(yt1, pyta),
            );
            v2 = vec4<f32>(
                c0 * dot(y2, pya) + c1 * dot(yt2, pyta),
                c0 * dot(y3, pya) + c1 * dot(yt3, pyta),
                c0 * dot(y4, pya) + c1 * dot(yt4, pyta),
                0.0,
            );
        }
        let r = wg_sum12(lid, sgLane, sgSize, 96u, v0, v1, v2);
        if (lid == 0u) {
            er_partials[base + 12u] = r.a.x;
            er_partials[base + 18u] = r.a.y;
            er_partials[base + 24u] = r.a.z;
            er_partials[base + 30u] = r.a.w;
            er_partials[base + 36u] = r.b.x;
            er_partials[base + upper_tri_idx(5u, 5u)] = r.b.y;
            er_partials[base + upper_tri_idx(0u, 5u)] = r.b.z;
            er_partials[base + upper_tri_idx(1u, 5u)] = r.b.w;
            er_partials[base + upper_tri_idx(2u, 5u)] = r.c.x;
            er_partials[base + upper_tri_idx(3u, 5u)] = r.c.y;
            er_partials[base + upper_tri_idx(4u, 5u)] = r.c.z;
        }
    }
}

// Apply Pre: single 64B cache-line read of [gTil, P^{-1}, (S^p P)^{-1}],
// interleaved vecs, in-register write_slot reuse, and skips dead writes on last iter! (7 storage bufs!)
@group(0) @binding(0) var<uniform> ea_u: SimUniforms;
@group(0) @binding(1) var<uniform> ea_tl: TwoLevelParams;
@group(0) @binding(2) var<storage, read> ea_cand: array<f32>;
@group(0) @binding(3) var<storage, read> ea_gradP: array<f32>;
@group(0) @binding(4) var<storage, read> ea_invGTil: array<f32>;
@group(0) @binding(5) var<storage, read_write> ea_vecs: array<f32>;
@group(0) @binding(6) var<storage, read> ea_state: array<u32>;
@group(0) @binding(7) var<storage, read_write> ea_zOut: array<f32>;
@group(0) @binding(8) var<storage, read_write> ea_scOut: array<f32>;

@compute @workgroup_size(64)
fn cb_tl_apply_pre(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let V = ea_u.vertexCount;
    if (i >= V) { return; }

    let cnt = u32(max(bitcast<i32>(ea_state[ST_SI + 1u]), 0));
    let write_slot = bitcast<i32>(ea_state[ST_SI + 8u]);
    let skip_save = bitcast<i32>(ea_state[ST_SI + 9u]) != 0;
    let gamma = bitcast<f32>(ea_state[ST_COEFFS + 12u]);
    let neg_scale = bitcast<f32>(ea_state[ST_COEFFS + 13u]);

    let gpi = i * 9u;
    let gi = vec3<f32>(ea_gradP[gpi + 0u], ea_gradP[gpi + 1u], ea_gradP[gpi + 2u]);
    let io = i * 16u;
    let gti = vec3<f32>(ea_invGTil[io + 0u], ea_invGTil[io + 1u], ea_invGTil[io + 2u]);
    let inv = Sym3(
        ea_invGTil[io + 4u], ea_invGTil[io + 5u], ea_invGTil[io + 6u],
        ea_invGTil[io + 7u], ea_invGTil[io + 8u], ea_invGTil[io + 9u],
    );
    let invTil = Sym3(
        ea_invGTil[io + 10u], ea_invGTil[io + 11u], ea_invGTil[io + 12u],
        ea_invGTil[io + 13u], ea_invGTil[io + 14u], ea_invGTil[io + 15u],
    );

    var sn = vec3<f32>(0.0);
    var yn = vec3<f32>(0.0);
    var ytn = vec3<f32>(0.0);
    if (write_slot >= 0 || !skip_save) {
        let xi = ap_ldV3_ro(&ea_cand, i);
        if (write_slot >= 0) {
            sn  = xi  - vec3<f32>(ea_vecs[gpi + 0u], ea_vecs[gpi + 1u], ea_vecs[gpi + 2u]);
            yn  = gi  - vec3<f32>(ea_vecs[gpi + 3u], ea_vecs[gpi + 4u], ea_vecs[gpi + 5u]);
            ytn = gti - vec3<f32>(ea_vecs[gpi + 6u], ea_vecs[gpi + 7u], ea_vecs[gpi + 8u]);
            if (!skip_save) {
                let bo = ((1u + u32(write_slot)) * V + i) * 9u;
                ea_vecs[bo + 0u] = sn.x;  ea_vecs[bo + 1u] = sn.y;  ea_vecs[bo + 2u] = sn.z;
                ea_vecs[bo + 3u] = yn.x;  ea_vecs[bo + 4u] = yn.y;  ea_vecs[bo + 5u] = yn.z;
                ea_vecs[bo + 6u] = ytn.x; ea_vecs[bo + 7u] = ytn.y; ea_vecs[bo + 8u] = ytn.z;
            }
        }
        if (!skip_save) {
            ea_vecs[gpi + 0u] = xi.x;  ea_vecs[gpi + 1u] = xi.y;  ea_vecs[gpi + 2u] = xi.z;
            ea_vecs[gpi + 3u] = gi.x;  ea_vecs[gpi + 4u] = gi.y;  ea_vecs[gpi + 5u] = gi.z;
            ea_vecs[gpi + 6u] = gti.x; ea_vecs[gpi + 7u] = gti.y; ea_vecs[gpi + 8u] = gti.z;
        }
    }

    var q = gi;
    var qTil = gti;
    var sc = vec3<f32>(0.0);
    // Invariant: active history slots are always 0..cnt-1; reuse in-register (sn, yn, ytn) for write_slot!
    for (var slot = 0u; slot < cnt; slot = slot + 1u) {
        let cs = bitcast<f32>(ea_state[ST_COEFFS + slot]);
        let cy = bitcast<f32>(ea_state[ST_COEFFS + 6u + slot]);
        if (cs != 0.0 || cy != 0.0) {
            if (i32(slot) == write_slot) {
                sc += sn * cs;
                q += yn * cy;
                qTil += ytn * cy;
            } else {
                let bo = ((1u + slot) * V + i) * 9u;
                sc   += vec3<f32>(ea_vecs[bo + 0u], ea_vecs[bo + 1u], ea_vecs[bo + 2u]) * cs;
                q    += vec3<f32>(ea_vecs[bo + 3u], ea_vecs[bo + 4u], ea_vecs[bo + 5u]) * cy;
                qTil += vec3<f32>(ea_vecs[bo + 6u], ea_vecs[bo + 7u], ea_vecs[bo + 8u]) * cy;
            }
        }
    }

    let z = mul_sym3(invTil, qTil) * (ea_tl.c1 * gamma * neg_scale);
    let locAndSc = (mul_sym3(inv, q) * (ea_tl.c0 * gamma) + sc) * neg_scale;
    ap_stV3(&ea_zOut, i, z);
    ap_stV3(&ea_scOut, i, locAndSc);
}

// =========================================================================
// 10. Morton-Ordered Step Utilities (Damp, Diag Finish/Measure, Unpermute)
// =========================================================================

// Relative 1-ring + micro-settling velocity damping in Morton vertex order
// graphCsr layout: [rowPtr(V+1), src(nnz)]
@group(0) @binding(0) var<uniform> dv_u: SimUniforms;
@group(0) @binding(1) var<storage, read> dv_rawVel: array<f32>;
@group(0) @binding(2) var<storage, read> dv_graphCsr: array<u32>;
@group(0) @binding(3) var<storage, read_write> dv_vel: array<f32>;

@compute @workgroup_size(64)
fn cb_damp_velocity(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let V = dv_u.vertexCount;
    if (i >= V) { return; }
    let o = i * 3u;
    var v = vec3<f32>(dv_rawVel[o], dv_rawVel[o + 1u], dv_rawVel[o + 2u]);

    if (dv_u.relDamping > 0.0) {
        let begin = dv_graphCsr[i];
        let end = dv_graphCsr[i + 1u];
        let srcOff = V + 1u;
        var avg = vec3<f32>(0.0);
        for (var e = begin; e < end; e = e + 1u) {
            let nb = dv_graphCsr[srcOff + e] * 3u;
            avg += vec3<f32>(dv_rawVel[nb], dv_rawVel[nb + 1u], dv_rawVel[nb + 2u]);
        }
        avg /= f32(max(end - begin, 1u));
        v = mix(v, avg, dv_u.relDamping);
    }

    if (dv_u.sleepSpeed > 0.0) {
        let speed = length(v);
        let remain = 1.0 - smoothstep(0.0, dv_u.sleepSpeed, speed);
        let w = remain * remain;
        v *= mix(1.0, dv_u.sleepFactor, w);
    }

    dv_vel[o] = v.x;
    dv_vel[o + 1u] = v.y;
    dv_vel[o + 2u] = v.z;
}

// Diagnostic-frame step finish in Morton vertex order (matches nedo.pFinishStep)
@group(0) @binding(0) var<uniform> fn_u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> fn_pos: array<f32>;
@group(0) @binding(2) var<storage, read> fn_cand: array<f32>;
@group(0) @binding(3) var<storage, read_write> fn_vel: array<f32>;
@group(0) @binding(4) var<storage, read_write> fn_rawVel: array<f32>;

@compute @workgroup_size(64)
fn cb_finish_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= fn_u.vertexCount) { return; }
    let o = i * 3u;
    let oldX = vec3<f32>(fn_pos[o], fn_pos[o + 1u], fn_pos[o + 2u]);
    let newX = vec3<f32>(fn_cand[o], fn_cand[o + 1u], fn_cand[o + 2u]);
    let prevV = vec3<f32>(fn_vel[o], fn_vel[o + 1u], fn_vel[o + 2u]);
    var newV = (newX - oldX) / fn_u.dt;

    if (fn_u.relDamping > 0.0) {
        let newSq = dot(newV, newV);
        let prevSq = dot(prevV, prevV);
        if (newSq > 1.0e-12 && prevSq > 1.0e-12) {
            let cosAngle = dot(newV, prevV) * inverseSqrt(newSq * prevSq);
            let rev = max(0.0, -cosAngle);
            newV *= 1.0 - min(0.45, fn_u.relDamping * 2.5) * rev;
        }
    }

    fn_vel[o] = newV.x; fn_vel[o + 1u] = newV.y; fn_vel[o + 2u] = newV.z;
    if (fn_u.relDamping > 0.0 || fn_u.sleepSpeed > 0.0) {
        fn_rawVel[o] = newV.x; fn_rawVel[o + 1u] = newV.y; fn_rawVel[o + 2u] = newV.z;
    }
    fn_pos[o] = newX.x; fn_pos[o + 1u] = newX.y; fn_pos[o + 2u] = newX.z;
}

// Diagnostic-frame step measurement in Morton order (matches nedo.pMeasureStep for shells & tets)
@group(0) @binding(0) var<uniform> ms_u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> ms_scalars: SimScalars;
@group(0) @binding(2) var<storage, read> ms_pos: array<f32>;
@group(0) @binding(3) var<storage, read> ms_vel: array<f32>;
@group(0) @binding(4) var<storage, read> ms_tets: array<u32>;
@group(0) @binding(5) var<storage, read> ms_dmInv: array<f32>;

fn cb_floatToOrderedU32(val: f32) -> u32 {
    let bits = bitcast<u32>(val);
    let mask = select(0x80000000u, 0xFFFFFFFFu, (bits & 0x80000000u) != 0u);
    return bits ^ mask;
}

@compute @workgroup_size(64)
fn cb_measure_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < ms_u.vertexCount) {
        let o = i * 3u;
        let v = vec3<f32>(ms_vel[o], ms_vel[o + 1u], ms_vel[o + 2u]);
        atomicMin(&ms_scalars.lowestYU32, cb_floatToOrderedU32(ms_pos[o + 1u]));
        atomicMax(&ms_scalars.maxSpeedSqU32, bitcast<u32>(dot(v, v)));
    }
    if (i < ms_u.tetCount) {
        let to = i * 4u;
        let p0 = ms_tets[to + 0u] * 3u;
        let p1 = ms_tets[to + 1u] * 3u;
        let p2 = ms_tets[to + 2u] * 3u;
        let p3 = ms_tets[to + 3u] * 3u;
        let x0 = vec3<f32>(ms_pos[p0], ms_pos[p0 + 1u], ms_pos[p0 + 2u]);
        let ds = mat3x3<f32>(
            vec3<f32>(ms_pos[p1], ms_pos[p1 + 1u], ms_pos[p1 + 2u]) - x0,
            vec3<f32>(ms_pos[p2], ms_pos[p2 + 1u], ms_pos[p2 + 2u]) - x0,
            vec3<f32>(ms_pos[p3], ms_pos[p3 + 1u], ms_pos[p3 + 2u]) - x0,
        );
        let mo = i * 9u;
        let dm = mat3x3<f32>(
            vec3<f32>(ms_dmInv[mo + 0u], ms_dmInv[mo + 1u], ms_dmInv[mo + 2u]),
            vec3<f32>(ms_dmInv[mo + 3u], ms_dmInv[mo + 4u], ms_dmInv[mo + 5u]),
            vec3<f32>(ms_dmInv[mo + 6u], ms_dmInv[mo + 7u], ms_dmInv[mo + 8u]),
        );
        let f = ds * dm;
        let detF = dot(f[0], cross(f[1], f[2]));
        if (detF <= 0.0) {
            atomicAdd(&ms_scalars.invertedTets, 1u);
        }
    }
}

// Scatter Morton cbPosBuf -> original-order posBuf (dispatched once at end of advanceSteps batch)
@group(0) @binding(0) var<uniform> up_u: SimUniforms;
@group(0) @binding(1) var<storage, read> up_perm: array<u32>;
@group(0) @binding(2) var<storage, read> up_cbPos: array<f32>;
@group(0) @binding(3) var<storage, read_write> up_origPos: array<f32>;

@compute @workgroup_size(64)
fn cb_unpermute_pos(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= up_u.vertexCount) { return; }
    let orig = up_perm[i] * 3u;
    let src = i * 3u;
    up_origPos[orig + 0u] = up_cbPos[src + 0u];
    up_origPos[orig + 1u] = up_cbPos[src + 1u];
    up_origPos[orig + 2u] = up_cbPos[src + 2u];
}

// Engine-swap sync: original (pos, vel) -> Morton (cbPos, cbVel, candidate)
@group(0) @binding(0) var<uniform> pi_u: SimUniforms;
@group(0) @binding(1) var<storage, read> pi_perm: array<u32>;
@group(0) @binding(2) var<storage, read> pi_origPos: array<f32>;
@group(0) @binding(3) var<storage, read> pi_origVel: array<f32>;
@group(0) @binding(4) var<storage, read_write> pi_cbPos: array<f32>;
@group(0) @binding(5) var<storage, read_write> pi_cbVel: array<f32>;
@group(0) @binding(6) var<storage, read_write> pi_cand: array<f32>;

@compute @workgroup_size(64)
fn cb_permute_in(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= pi_u.vertexCount) { return; }
    let orig = pi_perm[i] * 3u;
    let dst = i * 3u;
    let px = pi_origPos[orig + 0u]; let py = pi_origPos[orig + 1u]; let pz = pi_origPos[orig + 2u];
    pi_cbPos[dst + 0u] = px; pi_cbPos[dst + 1u] = py; pi_cbPos[dst + 2u] = pz;
    pi_cand[dst + 0u]  = px; pi_cand[dst + 1u]  = py; pi_cand[dst + 2u]  = pz;
    pi_cbVel[dst + 0u] = pi_origVel[orig + 0u];
    pi_cbVel[dst + 1u] = pi_origVel[orig + 1u];
    pi_cbVel[dst + 2u] = pi_origVel[orig + 2u];
}

// Engine-swap sync: Morton (cbPos, cbVel) -> original (pos, vel, candidate)
@group(0) @binding(0) var<uniform> po_u: SimUniforms;
@group(0) @binding(1) var<storage, read> po_perm: array<u32>;
@group(0) @binding(2) var<storage, read> po_cbPos: array<f32>;
@group(0) @binding(3) var<storage, read> po_cbVel: array<f32>;
@group(0) @binding(4) var<storage, read_write> po_origPos: array<f32>;
@group(0) @binding(5) var<storage, read_write> po_origVel: array<f32>;
@group(0) @binding(6) var<storage, read_write> po_cand: array<f32>;

@compute @workgroup_size(64)
fn cb_permute_out(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= po_u.vertexCount) { return; }
    let orig = po_perm[i] * 3u;
    let src = i * 3u;
    let px = po_cbPos[src + 0u]; let py = po_cbPos[src + 1u]; let pz = po_cbPos[src + 2u];
    po_origPos[orig + 0u] = px; po_origPos[orig + 1u] = py; po_origPos[orig + 2u] = pz;
    po_cand[orig + 0u]    = px; po_cand[orig + 1u]    = py; po_cand[orig + 2u]    = pz;
    po_origVel[orig + 0u] = po_cbVel[src + 0u];
    po_origVel[orig + 1u] = po_cbVel[src + 1u];
    po_origVel[orig + 2u] = po_cbVel[src + 2u];
}
