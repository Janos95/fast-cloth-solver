// =========================================================================
// Pure-WGSL Fused Gradient + 3x3 Block-Diagonal Hessian + Compact L-BFGS (M = 6)
// WebGPU backend for fast-cloth-solver:
//   - 100% FP32, portable workgroup reductions (no optional subgroups)
//   - Zero float CAS atomics: lock-free linked-list contact nodes carry BOTH
//     gradient (vec3) and exact normal+friction 3x3 Hessian (Sym3)
//   - Interleaved [grad.xyz, volVec.xyz] per tet corner (1 cache line per gather!)
//   - Iter-0 specialized fast path (skips reset, reduce, and 6x6 solve)
//   - 256-wide reduce with uniform maxSlots bound (zero wasted history passes)
//   - Strictly <= 8 storage buffers/stage & <= 4 KB workgroup memory
//     (100% compliant with minimum WebGPU spec across Chrome, Safari, Firefox, Dawn)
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
    maxSlots: u32,
    smoothA: f32,
    smoothB: f32,
};

struct CbContactNode {
    next: u32,
    gx: f32, gy: f32, gz: f32,
    h00: f32, h11: f32, h22: f32,
    h01: f32, h02: f32, h12: f32,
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
@group(0) @binding(1) var<storage, read_write> th_scalars: SimScalars;
@group(0) @binding(2) var<storage, read> th_x: array<f32>;
@group(0) @binding(3) var<storage, read> th_tets: array<u32>;
@group(0) @binding(4) var<storage, read> th_dmInv: array<f32>;
@group(0) @binding(5) var<storage, read> th_tetVol: array<f32>;
@group(0) @binding(6) var<storage, read_write> th_cornerGH: array<f32>;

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

    let scale = sqrt(max(vol * th_u.lam, 0.0));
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
// 2. Fused Self-Contact Gradient + 3x3 Hessian (VT & EE, 8 storage buffers)
//    Zero float CAS loops! Pushes both grad & Sym3 into lock-free linked list.
// =========================================================================

@group(0) @binding(0) var<uniform> cc_u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> cc_scalars: SimScalars;
@group(0) @binding(2) var<storage, read> cc_x: array<f32>;
@group(0) @binding(3) var<storage, read> cc_cur: array<f32>;
@group(0) @binding(4) var<storage, read> cc_prims: array<u32>;
@group(0) @binding(5) var<storage, read> cc_pairFirst: array<u32>;
@group(0) @binding(6) var<storage, read> cc_pairSecond: array<u32>;
@group(0) @binding(7) var<storage, read_write> cc_contactHeads: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> cc_contribs: array<CbContactNode>;

fn cc_readX(idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(cc_x[o], cc_x[o + 1u], cc_x[o + 2u]);
}

fn cc_readCur(idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(cc_cur[o], cc_cur[o + 1u], cc_cur[o + 2u]);
}

fn recordContactGH(vid: u32, w: f32, fBase: vec3<f32>, n: vec3<f32>, kn: f32, kf: f32) {
    if (w == 0.0) { return; }
    let slot = atomicAdd(&cc_scalars.contribCount, 1u);
    if (slot < cc_u.maxContribs) {
        let prev = atomicExchange(&cc_contactHeads[vid], slot + 1u);
        let g = fBase * w;
        let w2 = w * w;
        let a = (kn - kf) * w2;
        let b = kf * w2;
        cc_contribs[slot] = CbContactNode(
            prev,
            g.x, g.y, g.z,
            b + a * n.x * n.x,
            b + a * n.y * n.y,
            b + a * n.z * n.z,
            a * n.x * n.y,
            a * n.x * n.z,
            a * n.y * n.z,
        );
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

@compute @workgroup_size(128)
fn cb_contact_vt_grad_hdiag(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let count = min(atomicLoad(&cc_scalars.vtCount), cc_u.maxVtPairs);
    let stride = nwg.x * 128u;
    let r = cc_u.clothRadius;
    let r2 = r * r;
    var pair = gid.x;
    while (pair < count) {
        let v0 = cc_pairFirst[pair];
        let face = cc_pairSecond[pair];
        let fo = face * 3u;
        let v1 = cc_prims[fo];
        let v2 = cc_prims[fo + 1u];
        let v3 = cc_prims[fo + 2u];
        let p = cc_readX(v0);
        let a = cc_readX(v1);
        let b = cc_readX(v2);
        let c = cc_readX(v3);

        let lo = min(a, min(b, c));
        let hi = max(a, max(b, c));
        let mag = max(1.0, max(maxComp3(abs(p)), max(maxComp3(abs(lo)), maxComp3(abs(hi)))));
        let cutoff = r + 40.0 * max(1.0e-6, 4.76837158203125e-7 * mag);
        let gap = max(max(lo - p, p - hi), vec3<f32>(0.0));
        if (dot(gap, gap) <= cutoff * cutoff) {
            let ab = b - a;
            let ac = c - a;
            let axis = cross(ab, ac);
            let axisSq = dot(axis, axis);
            let edgeSq = max(dot(ab, ab), max(dot(ac, ac), dot(c - b, c - b)));
            let ptAxis = dot(p - a, axis);
            let bAxis = dot(ab, axis);
            let cAxis = dot(ac, axis);
            let loAxis = min(0.0, min(bAxis, cAxis));
            let hiAxis = max(0.0, max(bAxis, cAxis));
            let sepAxis = max(0.0, max(loAxis - ptAxis, ptAxis - hiAxis));
            if (!(axisSq > 1.0e-6 * edgeSq * edgeSq && sepAxis * sepAxis > cutoff * cutoff * axisSq)) {
                let bary = triClosest(a, b, c, p);
                let cl = a * bary.x + b * bary.y + c * bary.z;
                let sep = p - cl;
                let d2 = dot(sep, sep);
                if (d2 < r2 && d2 > 0.0) {
                    let d = sqrt(d2);
                    let n = sep / d;
                    let pen = r - d;
                    let kn = 2.0 * cc_u.clothStiffness * (pen / r);
                    let load = cc_u.clothStiffness * (pen / r) * pen;
                    let w = vec4<f32>(1.0, -bary.x, -bary.y, -bary.z);
                    let rel = w.x * (p - cc_readCur(v0))
                            + w.y * (a - cc_readCur(v1))
                            + w.z * (b - cc_readCur(v2))
                            + w.w * (c - cc_readCur(v3));
                    let fgk = frictionGradAndKf(rel, n, cc_u.friction * load, cc_u.frictionEps);
                    let fBase = -load * n + fgk.xyz;
                    let kf = fgk.w;
                    recordContactGH(v0, w.x, fBase, n, kn, kf);
                    recordContactGH(v1, w.y, fBase, n, kn, kf);
                    recordContactGH(v2, w.z, fBase, n, kn, kf);
                    recordContactGH(v3, w.w, fBase, n, kn, kf);
                }
            }
        }
        pair += stride;
    }
}

@compute @workgroup_size(128)
fn cb_contact_ee_grad_hdiag(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let count = min(atomicLoad(&cc_scalars.eeCount), cc_u.maxEePairs);
    let stride = nwg.x * 128u;
    let r = cc_u.clothRadius;
    let r2 = r * r;
    var pair = gid.x;
    while (pair < count) {
        let e0 = cc_pairFirst[pair];
        let e1 = cc_pairSecond[pair];
        let a0 = cc_prims[e0 * 2u];
        let a1 = cc_prims[e0 * 2u + 1u];
        let b0 = cc_prims[e1 * 2u];
        let b1 = cc_prims[e1 * 2u + 1u];
        let pa0 = cc_readX(a0); let pa1 = cc_readX(a1);
        let pb0 = cc_readX(b0); let pb1 = cc_readX(b1);

        let lo1 = min(pa0, pa1); let hi1 = max(pa0, pa1);
        let lo2 = min(pb0, pb1); let hi2 = max(pb0, pb1);
        let mag = max(1.0, max(max(maxComp3(abs(lo1)), maxComp3(abs(hi1))), max(maxComp3(abs(lo2)), maxComp3(abs(hi2)))));
        let cutoff = r + 40.0 * max(1.0e-6, 4.76837158203125e-7 * mag);
        let gap = max(max(lo1 - hi2, lo2 - hi1), vec3<f32>(0.0));
        if (dot(gap, gap) <= cutoff * cutoff) {
            let d1 = pa1 - pa0; let d2 = pb1 - pb0;
            let axis = cross(d1, d2);
            let axisSq = dot(axis, axis);
            let bAxis = dot(d1, axis);
            let cAxis = dot(pb0 - pa0, axis);
            let dAxis = dot(pb1 - pa0, axis);
            let sepAxis = max(0.0, max(min(0.0, bAxis) - max(cAxis, dAxis), min(cAxis, dAxis) - max(0.0, bAxis)));
            if (!(axisSq > 1.0e-8 * dot(d1, d1) * dot(d2, d2) && sepAxis * sepAxis > cutoff * cutoff * axisSq)) {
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
                if (dist2 < r2 && dist2 > 0.0) {
                    let d = sqrt(dist2);
                    let n = sep / d;
                    let pen = r - d;
                    let kn = 2.0 * cc_u.clothStiffness * (pen / r);
                    let load = cc_u.clothStiffness * (pen / r) * pen;
                    let w0 = 1.0 - s; let w1 = s; let w2 = t - 1.0; let w3 = -t;
                    let rel = w0 * (pa0 - cc_readCur(a0))
                            + w1 * (pa1 - cc_readCur(a1))
                            + w2 * (pb0 - cc_readCur(b0))
                            + w3 * (pb1 - cc_readCur(b1));
                    let fgk = frictionGradAndKf(rel, n, cc_u.friction * load, cc_u.frictionEps);
                    let fBase = -load * n + fgk.xyz;
                    let kf = fgk.w;
                    // Directed EE pairs in NeDO scatter only onto source edge endpoints (a0, a1)
                    recordContactGH(a0, w0, fBase, n, kn, kf);
                    recordContactGH(a1, w1, fBase, n, kn, kf);
                }
            }
        }
        pair += stride;
    }
}

// =========================================================================
// 3. Fused Gather Gradient + 3x3 Hessian (7 storage buffers, 1 CSR walk!)
// =========================================================================

@group(0) @binding(0) var<uniform> cg_u: SimUniforms;
@group(0) @binding(1) var<storage, read> cg_cornerGH: array<f32>;
@group(0) @binding(2) var<storage, read> cg_vRowPtr: array<u32>;
@group(0) @binding(3) var<storage, read> cg_vCorner: array<u32>;
@group(0) @binding(4) var<storage, read_write> cg_contactHeads: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> cg_contribs: array<CbContactNode>;
@group(0) @binding(6) var<storage, read_write> cg_grad: array<f32>;
@group(0) @binding(7) var<storage, read_write> cg_hdiag: array<f32>;

@compute @workgroup_size(32)
fn cb_gather_grad_hdiag(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= cg_u.vertexCount) { return; }

    var g = vec3<f32>(0.0);
    var h00 = 0.0; var h11 = 0.0; var h22 = 0.0;
    var h01 = 0.0; var h02 = 0.0; var h12 = 0.0;

    let begin = cg_vRowPtr[i];
    let end = cg_vRowPtr[i + 1u];
    for (var idx = begin; idx < end; idx = idx + 1u) {
        let co = cg_vCorner[idx] * 6u;
        g.x += cg_cornerGH[co + 0u];
        g.y += cg_cornerGH[co + 1u];
        g.z += cg_cornerGH[co + 2u];
        let vx = cg_cornerGH[co + 3u];
        let vy = cg_cornerGH[co + 4u];
        let vz = cg_cornerGH[co + 5u];
        h00 += vx * vx;
        h11 += vy * vy;
        h22 += vz * vz;
        h01 += vx * vy;
        h02 += vx * vz;
        h12 += vy * vz;
    }

    var link = atomicExchange(&cg_contactHeads[i], 0u);
    while (link != 0u) {
        let node = cg_contribs[link - 1u];
        g.x += node.gx; g.y += node.gy; g.z += node.gz;
        h00 += node.h00; h11 += node.h11; h22 += node.h22;
        h01 += node.h01; h02 += node.h02; h12 += node.h12;
        link = node.next;
    }

    let vo = i * 3u;
    cg_grad[vo + 0u] = g.x;
    cg_grad[vo + 1u] = g.y;
    cg_grad[vo + 2u] = g.z;

    let ho = i * 6u;
    cg_hdiag[ho + 0u] = h00;
    cg_hdiag[ho + 1u] = h11;
    cg_hdiag[ho + 2u] = h22;
    cg_hdiag[ho + 3u] = h01;
    cg_hdiag[ho + 4u] = h02;
    cg_hdiag[ho + 5u] = h12;
}

// =========================================================================
// 3B. Shell/Cloth Gather Gradient + Contact 3x3 Hessian (7 storage buffers)
//     (Elastic shear/area/bend isotropic Hessian is pre-folded into staticH!)
// =========================================================================

@group(0) @binding(0) var<uniform> sg_u: SimUniforms;
@group(0) @binding(1) var<storage, read> sg_cornerGrad: array<f32>;
@group(0) @binding(2) var<storage, read> sg_vRowPtr: array<u32>;
@group(0) @binding(3) var<storage, read> sg_vCorner: array<u32>;
@group(0) @binding(4) var<storage, read_write> sg_contactHeads: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> sg_contribs: array<CbContactNode>;
@group(0) @binding(6) var<storage, read_write> sg_grad: array<f32>;
@group(0) @binding(7) var<storage, read_write> sg_hdiag: array<f32>;

@compute @workgroup_size(32)
fn cb_gather_shell_grad_hdiag(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= sg_u.vertexCount) { return; }

    var g = vec3<f32>(0.0);
    let begin = sg_vRowPtr[i];
    let end = sg_vRowPtr[i + 1u];
    for (var idx = begin; idx < end; idx = idx + 1u) {
        let co = sg_vCorner[idx] * 3u;
        g.x += sg_cornerGrad[co + 0u];
        g.y += sg_cornerGrad[co + 1u];
        g.z += sg_cornerGrad[co + 2u];
    }

    var h00 = 0.0; var h11 = 0.0; var h22 = 0.0;
    var h01 = 0.0; var h02 = 0.0; var h12 = 0.0;
    var link = atomicExchange(&sg_contactHeads[i], 0u);
    while (link != 0u) {
        let node = sg_contribs[link - 1u];
        g.x += node.gx; g.y += node.gy; g.z += node.gz;
        h00 += node.h00; h11 += node.h11; h22 += node.h22;
        h01 += node.h01; h02 += node.h02; h12 += node.h12;
        link = node.next;
    }

    let vo = i * 3u;
    sg_grad[vo + 0u] = g.x;
    sg_grad[vo + 1u] = g.y;
    sg_grad[vo + 2u] = g.z;

    let ho = i * 6u;
    sg_hdiag[ho + 0u] = h00;
    sg_hdiag[ho + 1u] = h11;
    sg_hdiag[ho + 2u] = h22;
    sg_hdiag[ho + 3u] = h01;
    sg_hdiag[ho + 4u] = h02;
    sg_hdiag[ho + 5u] = h12;
}

// =========================================================================
// 3C. Degree-Normalized 1-Ring Symmetric Graph Low-Pass Filter (4 storage buffers)
//     Boosts smooth bounce/elastic modes & damps high-frequency contact jitter.
// =========================================================================

@group(0) @binding(0) var<uniform> sm_u: SimUniforms;
@group(0) @binding(1) var<uniform> sm_p: LbfgsParams;
@group(0) @binding(2) var<storage, read> sm_src: array<f32>;
@group(0) @binding(3) var<storage, read> sm_rowPtr: array<u32>;
@group(0) @binding(4) var<storage, read> sm_colIdx: array<u32>;
@group(0) @binding(5) var<storage, read_write> sm_dst: array<f32>;

@compute @workgroup_size(64)
fn cb_smooth_vec3(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= sm_u.vertexCount) { return; }
    let o = i * 3u;
    let vi = vec3<f32>(sm_src[o], sm_src[o + 1u], sm_src[o + 2u]);
    let beg = sm_rowPtr[i];
    let end = sm_rowPtr[i + 1u];
    let di = f32(max(end - beg, 1u));
    var sum = vec3<f32>(0.0);
    for (var e = beg; e < end; e = e + 1u) {
        let j = sm_colIdx[e];
        let dj = f32(max(sm_rowPtr[j + 1u] - sm_rowPtr[j], 1u));
        let jo = j * 3u;
        sum += vec3<f32>(sm_src[jo], sm_src[jo + 1u], sm_src[jo + 2u]) * inverseSqrt(di * dj);
    }
    var out = sm_p.smoothA * vi + sm_p.smoothB * sum;
    let mvd = sm_p.maxVertDisp;
    if (mvd > 0.0) {
        let u2 = dot(out, out);
        if (u2 > mvd * mvd) {
            out *= mvd * inverseSqrt(u2);
        }
    }
    sm_dst[o] = out.x;
    sm_dst[o + 1u] = out.y;
    sm_dst[o + 2u] = out.z;
}

// =========================================================================
// 4. Fused Vertex Energy + Body Contact + StaticH + RMS Partial (8 storage buffers)
//    restMassH: 5 floats/vert = [rest.x, rest.y, rest.z, mass, staticH]
// =========================================================================

@group(0) @binding(0) var<uniform> ve_u: SimUniforms;
@group(0) @binding(1) var<storage, read> ve_x: array<f32>;
@group(0) @binding(2) var<storage, read> ve_inertial: array<f32>;
@group(0) @binding(3) var<storage, read> ve_cur: array<f32>;
@group(0) @binding(4) var<storage, read> ve_restMassH: array<f32>;
@group(0) @binding(5) var<storage, read> ve_bodyContact: array<f32>;
@group(0) @binding(6) var<storage, read_write> ve_grad: array<f32>;
@group(0) @binding(7) var<storage, read_write> ve_hdiag: array<f32>;
@group(0) @binding(8) var<storage, read_write> ve_rmsPartial: array<vec2<f32>>;

var<workgroup> ve_rmsScratch: array<f32, 64>;

@compute @workgroup_size(64)
fn cb_vertex_energy_hdiag(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) group: vec3<u32>
) {
    let i = gid.x;
    var g = vec3<f32>(0.0);

    if (i < ve_u.vertexCount) {
        let o = i * 3u;
        let xi = vec3<f32>(ve_x[o], ve_x[o + 1u], ve_x[o + 2u]);
        let inrt = vec3<f32>(ve_inertial[o], ve_inertial[o + 1u], ve_inertial[o + 2u]);
        let cur = vec3<f32>(ve_cur[o], ve_cur[o + 1u], ve_cur[o + 2u]);

        let rmo = i * 5u;
        let iRest = vec3<f32>(ve_restMassH[rmo], ve_restMassH[rmo + 1u], ve_restMassH[rmo + 2u]);
        let m = ve_restMassH[rmo + 3u];
        let staticH = ve_restMassH[rmo + 4u];

        var iso = staticH + m * ve_u.invDt2;
        g = vec3<f32>(ve_grad[o], ve_grad[o + 1u], ve_grad[o + 2u]) + (m * ve_u.invDt2) * (xi - inrt);
        if (ve_u.massDamping > 0.0) {
            let md = m * ve_u.massDamping / ve_u.dt;
            g += md * (xi - cur);
            iso += md;
        }
        g.y += ve_u.gravity * m;

        let ho = i * 6u;
        var h00 = ve_hdiag[ho + 0u] + iso;
        var h11 = ve_hdiag[ho + 1u] + iso;
        var h22 = ve_hdiag[ho + 2u] + iso;
        var h01 = ve_hdiag[ho + 3u];
        var h02 = ve_hdiag[ho + 4u];
        var h12 = ve_hdiag[ho + 5u];

        // Body contact (ground box / sphere) normal + Coulomb friction grad & Hessian
        let bo = i * 6u;
        let bPt = vec3<f32>(ve_bodyContact[bo], ve_bodyContact[bo + 1u], ve_bodyContact[bo + 2u]);
        let bN = vec3<f32>(ve_bodyContact[bo + 3u], ve_bodyContact[bo + 4u], ve_bodyContact[bo + 5u]);
        let gap = dot(xi - bPt, bN);
        let pen = max(ve_u.bodyRadius - gap, 0.0);
        if (pen > 0.0) {
            let load = ve_u.bodyStiffness * (pen / ve_u.bodyRadius) * pen;
            g -= load * bN;
            let kn = 2.0 * ve_u.bodyStiffness * (pen / ve_u.bodyRadius);

            var rel = xi - cur;
            let onSphere = ve_u.sphereRadius > 0.0 && bPt.y > 1.0e-6;
            if (onSphere && ve_u.sphereTurn != 0.0) {
                let s = sin(ve_u.sphereTurn);
                let c = 1.0 - cos(ve_u.sphereTurn);
                rel -= vec3<f32>(c * bPt.x + s * bPt.z, 0.0, c * bPt.z - s * bPt.x);
            }
            let fgk = frictionGradAndKf(rel, bN, ve_u.bodyFriction * load, ve_u.frictionEps);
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
        if (ve_u.grabStiffness > 0.0 && ve_u.grabVertex < ve_u.vertexCount) {
            let go = ve_u.grabVertex * 5u;
            let gRest = vec3<f32>(ve_restMassH[go], ve_restMassH[go + 1u], ve_restMassH[go + 2u]);
            let rDiff = iRest - gRest;
            let r2 = dot(rDiff, rDiff);
            let sigma2 = ve_u.grabRadius * ve_u.grabRadius;
            let sheetSize = max(1u, ve_u.vertexCount / 3u);
            let sameSheet = ve_u.sphereRadius == 0.0 || i / sheetSize == ve_u.grabVertex / sheetSize;
            if (sameSheet && r2 < 9.0 * sigma2) {
                let w = exp(-0.5 * r2 / sigma2);
                let targetOffset = select(vec3<f32>(0.0), rDiff, ve_u.tetCount > 0u);
                let pullPt = vec3<f32>(ve_u.grabTargetX, ve_u.grabTargetY, ve_u.grabTargetZ) + targetOffset;
                let pullDiff = pullPt - xi;
                let pullDist = length(pullDiff);
                let maxPullDisp = select(0.22, 0.35, ve_u.tetCount > 0u);
                let capScale = select(1.0, maxPullDisp / pullDist, pullDist > maxPullDisp);
                let kw = ve_u.grabStiffness * w * capScale;
                g -= kw * pullDiff;
                h00 += kw; h11 += kw; h22 += kw;
            }
        }

        ve_grad[o + 0u] = g.x;
        ve_grad[o + 1u] = g.y;
        ve_grad[o + 2u] = g.z;

        ve_hdiag[ho + 0u] = h00;
        ve_hdiag[ho + 1u] = h11;
        ve_hdiag[ho + 2u] = h22;
        ve_hdiag[ho + 3u] = h01;
        ve_hdiag[ho + 4u] = h02;
        ve_hdiag[ho + 5u] = h12;
    }

    // Exact NeDO RMS partial reduction for diagnostics compatibility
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
        ve_rmsPartial[group.x] = vec2<f32>(peak, ve_rmsScratch[0]);
    }
}

// =========================================================================
// 5. CB-LBFGS Iter-0 Fast Path: Reset State + Save x_prev/g_prev + Apply + DAT Init
//    (Skips pResetStep, pReduce, and pFinishSolve completely on iter 0! 8 storage buffers)
// =========================================================================

@group(0) @binding(0) var<uniform> i0_u: SimUniforms;
@group(0) @binding(1) var<uniform> i0_p: LbfgsParams;
@group(0) @binding(2) var<storage, read_write> i0_scalars: SimScalars;
@group(0) @binding(3) var<storage, read> i0_cand: array<f32>;
@group(0) @binding(4) var<storage, read> i0_grad: array<f32>;
@group(0) @binding(5) var<storage, read> i0_hdiag: array<f32>;
@group(0) @binding(6) var<storage, read_write> i0_vecs: array<f32>;
@group(0) @binding(7) var<storage, read_write> i0_state: array<u32>;
@group(0) @binding(8) var<storage, read_write> i0_disp: array<f32>;
@group(0) @binding(9) var<storage, read_write> i0_fractions: array<atomic<u32>>;

@compute @workgroup_size(64)
fn cblbfgs_apply_iter0_dat_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i == 0u) {
        atomicStore(&i0_scalars.refreshFlag, 0u);
        i0_state[ST_SI + 0u] = bitcast<u32>(1i);
        i0_state[ST_SI + 1u] = bitcast<u32>(0i);
        i0_state[ST_SI + 8u] = bitcast<u32>(-1i);
        i0_state[ST_SF + 0u] = bitcast<u32>(1.0f);
    }
    let V = i0_u.vertexCount;
    if (i >= V) { return; }

    let o = i * 3u;
    let xi = vec3<f32>(i0_cand[o], i0_cand[o + 1u], i0_cand[o + 2u]);
    let gi = vec3<f32>(i0_grad[o], i0_grad[o + 1u], i0_grad[o + 2u]);

    // Save x_prev (slot 0) and g_prev (slot 1)
    let po = (VEC_XPREV * V + i) * 3u;
    i0_vecs[po] = xi.x; i0_vecs[po + 1u] = xi.y; i0_vecs[po + 2u] = xi.z;
    let go = (VEC_GPREV * V + i) * 3u;
    i0_vecs[go] = gi.x; i0_vecs[go + 1u] = gi.y; i0_vecs[go + 2u] = gi.z;

    let hi = ld_sym3(&i0_hdiag, i);
    let inv = inv_sym3(hi);
    var u = mul_sym3(inv, gi) * (-i0_p.alpha0);
    let mvd = i0_p.maxVertDisp;
    if (mvd > 0.0) {
        let u2 = dot(u, u);
        if (u2 > mvd * mvd) {
            u *= mvd * inverseSqrt(u2);
        }
    }

    i0_disp[o] = u.x; i0_disp[o + 1u] = u.y; i0_disp[o + 2u] = u.z;
    atomicStore(&i0_fractions[i], bitcast<u32>(1.0f));
}

// =========================================================================
// 6. CB-LBFGS 64-Wide Reduce with 12-Lane Batched Tree & Uniform maxSlots
//    (6 storage buffers, 3 KB workgroup mem — 3.5x fewer workgroup barriers!)
// =========================================================================

@group(0) @binding(0) var<uniform> rd_u: SimUniforms;
@group(0) @binding(1) var<uniform> rd_p: LbfgsParams;
@group(0) @binding(2) var<storage, read> rd_cand: array<f32>;
@group(0) @binding(3) var<storage, read> rd_grad: array<f32>;
@group(0) @binding(4) var<storage, read> rd_hdiag: array<f32>;
@group(0) @binding(5) var<storage, read> rd_vecs: array<f32>;
@group(0) @binding(6) var<storage, read> rd_state: array<u32>;
@group(0) @binding(7) var<storage, read_write> rd_partials: array<f32>;

var<workgroup> rd_r0: array<vec4<f32>, 64>;
var<workgroup> rd_r1: array<vec4<f32>, 64>;
var<workgroup> rd_r2: array<vec4<f32>, 64>;

struct Red12 { a: vec4<f32>, b: vec4<f32>, c: vec4<f32> };

fn wg_sum8(lid: u32, v0: vec4<f32>, v1: vec4<f32>) -> array<vec4<f32>, 2> {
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

fn wg_sum12(lid: u32, v0: vec4<f32>, v1: vec4<f32>, v2: vec4<f32>) -> Red12 {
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
    let is_valid = i < V;
    let count = u32(max(bitcast<i32>(rd_state[ST_SI + 1u]), 0));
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

    // Reduce all 7 core dot products in ONE 8-lane barrier tree!
    let c = wg_sum8(
        lid,
        vec4<f32>(dot(sn, yn), dot(sn, ms), dot(yn, pyn), dot(gi, sn)),
        vec4<f32>(dot(gp, sn), dot(gi, pg), dot(yn, pg), 0.0),
    );
    if (lid == 0u) {
        rd_partials[base + 0u] = c[0].x;
        rd_partials[base + 1u] = c[0].y;
        rd_partials[base + 2u] = c[0].z;
        rd_partials[base + 3u] = c[0].w;
        rd_partials[base + 4u] = c[1].x;
        rd_partials[base + 5u] = c[1].y;
        rd_partials[base + 6u] = c[1].z;
    }

    if (lid >= 7u && lid < 58u) {
        rd_partials[base + lid] = 0.0;
    }
    workgroupBarrier();

    // Uniform upper bound rd_p.maxSlots = min(iterIndex - 1, 6):
    // Reduce ALL (6 + a) <= 11 dots for slot `a` in ONE SINGLE 12-lane barrier tree!
    let maxSlots = rd_p.maxSlots;
    for (var a = 0u; a < maxSlots; a = a + 1u) {
        let do_a = is_valid && (a < count);
        let sa = select(vec3<f32>(0.0), rd_v3(&rd_vecs, (VEC_SBASE + a) * V + i), do_a);
        let ya = select(vec3<f32>(0.0), rd_v3(&rd_vecs, (VEC_YBASE + a) * V + i), do_a);
        let pya = select(vec3<f32>(0.0), mul_sym3(inv, ya), do_a);

        let y0 = select(vec3<f32>(0.0), rd_v3(&rd_vecs, (VEC_YBASE + 0u) * V + i), do_a && (0u < a));
        let y1 = select(vec3<f32>(0.0), rd_v3(&rd_vecs, (VEC_YBASE + 1u) * V + i), do_a && (1u < a));
        let y2 = select(vec3<f32>(0.0), rd_v3(&rd_vecs, (VEC_YBASE + 2u) * V + i), do_a && (2u < a));
        let y3 = select(vec3<f32>(0.0), rd_v3(&rd_vecs, (VEC_YBASE + 3u) * V + i), do_a && (3u < a));
        let y4 = select(vec3<f32>(0.0), rd_v3(&rd_vecs, (VEC_YBASE + 4u) * V + i), do_a && (4u < a));

        let r = wg_sum12(
            lid,
            vec4<f32>(dot(sa, yn), dot(sn, ya), dot(ya, pyn), dot(sa, gi)),
            vec4<f32>(dot(ya, pg), dot(ya, pya), dot(y0, pya), dot(y1, pya)),
            vec4<f32>(dot(y2, pya), dot(y3, pya), dot(y4, pya), 0.0),
        );
        if (lid == 0u && a < count) {
            rd_partials[base + 7u + a] = r.a.x;
            rd_partials[base + 13u + a] = r.a.y;
            rd_partials[base + 19u + a] = r.a.z;
            rd_partials[base + 25u + a] = r.a.w;
            rd_partials[base + 31u + a] = r.b.x;
            rd_partials[base + upper_tri_idx(a, a)] = r.b.y;
            if (0u < a) { rd_partials[base + upper_tri_idx(0u, a)] = r.b.z; }
            if (1u < a) { rd_partials[base + upper_tri_idx(1u, a)] = r.b.w; }
            if (2u < a) { rd_partials[base + upper_tri_idx(2u, a)] = r.c.x; }
            if (3u < a) { rd_partials[base + upper_tri_idx(3u, a)] = r.c.y; }
            if (4u < a) { rd_partials[base + upper_tri_idx(4u, a)] = r.c.z; }
        }
    }
}

// =========================================================================
// 7. CB-LBFGS Finish + 6x6 Compact Solve (2 storage buffers, race-free!)
// =========================================================================

@group(0) @binding(0) var<uniform> fs_p: LbfgsParams;
@group(0) @binding(1) var<storage, read> fs_partials: array<f32>;
@group(0) @binding(2) var<storage, read_write> fs_state: array<u32>;

var<workgroup> fs_psmem: array<f32, 256>;
var<workgroup> fs_wf: array<f32, 64>;

fn st_get_i32(idx: u32) -> i32 { return bitcast<i32>(fs_state[ST_SI + idx]); }
fn st_set_i32(idx: u32, v: i32) { fs_state[ST_SI + idx] = bitcast<u32>(v); }
fn st_get_sf(idx: u32) -> f32 { return bitcast<f32>(fs_state[ST_SF + idx]); }
fn st_set_sf(idx: u32, v: f32) { fs_state[ST_SF + idx] = bitcast<u32>(v); }
fn st_set_c(idx: u32, v: f32) { fs_state[ST_COEFFS + idx] = bitcast<u32>(v); }

@compute @workgroup_size(256)
fn cblbfgs_finish_solve(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    let slot = lid & 63u;
    let grp = lid >> 6u; // 0..3: 4 threads cooperate per reduction slot!

    var sum = 0.0;
    if (slot < 58u) {
        let nb = fs_p.nBlocks;
        for (var b = grp; b < nb; b = b + 4u) {
            sum += fs_partials[b * 64u + slot];
        }
    }
    fs_psmem[lid] = sum;
    workgroupBarrier();

    if (lid < 58u) {
        fs_wf[lid] = fs_psmem[lid] + fs_psmem[lid + 64u] + fs_psmem[lid + 128u] + fs_psmem[lid + 192u];
    }
    workgroupBarrier();

    if (lid != 0u) { return; }

    let iter_in_step = st_get_i32(0u);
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
// 8. CB-LBFGS Apply + Commit History + Init DAT (8 storage buffers exact!)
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
