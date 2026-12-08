#!/usr/bin/env node
// =========================================================================
// Headless Dawn Regression & Performance Harness: Scripted T-Shirt Drag-and-Fold
// Usage: node web/bench_dawn_fold.mjs [size=3k] [K=5]
//
// Runs 1 quality pass (per-frame grad RMS & overflow monitoring, end-of-phase
// CPU triangle-triangle self-intersection count, NaN/Inf check, min Y vs table,
// and mid-carry dispatch count) followed by 3 clean timing runs (reporting
// median us/substep and real-time factor per phase).
// =========================================================================

import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const size = process.argv[2] || "3k";
const K = +(process.argv[3] || 5);
const SUB = 10;
let substepDt = 1 / 300; // set from solver.params.timestep in runFold
const TIMING_RUNS = 3;
const TABLE_TOP_Y = 0.2;

const require = createRequire(path.join(__dirname, "package.json"));
const W = require("webgpu");
Object.assign(globalThis, W.globals);

globalThis.fetch = async (u) => {
    const url = typeof u === "string" ? new URL(u, import.meta.url) : u;
    const b = fs.readFileSync(url);
    return { ok: true, status: 200, arrayBuffer: async () => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) };
};

const vendor = pathToFileURL(path.join(__dirname, "vendor") + "/");
const { loadManipulationAsset, loadWeightsAsset } = await import(new URL("nedo_runtime.js", vendor));
const { DualEngineSolver } = await import(pathToFileURL(path.join(__dirname, "engine_bridge.js")));

// -------------------------------------------------------------------------
// Exact CPU Triangle-Triangle Self-Intersection Counter (Uniform Grid)
// -------------------------------------------------------------------------
function segTriIntersect(
    p0x, p0y, p0z, p1x, p1y, p1z,
    ax, ay, az, bx, by, bz, cx, cy, cz
) {
    const dx = p1x - p0x, dy = p1y - p0y, dz = p1z - p0z;
    const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
    const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
    const hx = dy * e2z - dz * e2y;
    const hy = dz * e2x - dx * e2z;
    const hz = dx * e2y - dy * e2x;
    const det = e1x * hx + e1y * hy + e1z * hz;
    if (det > -1e-12 && det < 1e-12) return false;
    const invDet = 1.0 / det;
    const sx = p0x - ax, sy = p0y - ay, sz = p0z - az;
    const u = (sx * hx + sy * hy + sz * hz) * invDet;
    if (u < -1e-7 || u > 1.0 + 1e-7) return false;
    const qx = sy * e1z - sz * e1y;
    const qy = sz * e1x - sx * e1z;
    const qz = sx * e1y - sy * e1x;
    const v = (dx * qx + dy * qy + dz * qz) * invDet;
    if (v < -1e-7 || u + v > 1.0 + 1e-7) return false;
    const t = (e2x * qx + e2y * qy + e2z * qz) * invDet;
    return t >= -1e-7 && t <= 1.0 + 1e-7;
}

function orient2D(ax, ay, bx, by, cx, cy) {
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

function segSeg2D(ax, ay, bx, by, cx, cy, dx, dy) {
    const d1 = orient2D(cx, cy, dx, dy, ax, ay);
    const d2 = orient2D(cx, cy, dx, dy, bx, by);
    const d3 = orient2D(ax, ay, bx, by, cx, cy);
    const d4 = orient2D(ax, ay, bx, by, dx, dy);
    return ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0));
}

function ptInTri2D(px, py, ax, ay, bx, by, cx, cy) {
    const o1 = orient2D(ax, ay, bx, by, px, py);
    const o2 = orient2D(bx, by, cx, cy, px, py);
    const o3 = orient2D(cx, cy, ax, ay, px, py);
    return (o1 >= -1e-9 && o2 >= -1e-9 && o3 >= -1e-9) || (o1 <= 1e-9 && o2 <= 1e-9 && o3 <= 1e-9);
}

function coplanarTriTri(
    a0x, a0y, a0z, a1x, a1y, a1z, a2x, a2y, a2z,
    b0x, b0y, b0z, b1x, b1y, b1z, b2x, b2y, b2z,
    nx, ny, nz
) {
    const ax = Math.abs(nx), ay = Math.abs(ny), az = Math.abs(nz);
    let p0u, p0v, p1u, p1v, p2u, p2v, q0u, q0v, q1u, q1v, q2u, q2v;
    if (ax >= ay && ax >= az) {
        p0u = a0y; p0v = a0z; p1u = a1y; p1v = a1z; p2u = a2y; p2v = a2z;
        q0u = b0y; q0v = b0z; q1u = b1y; q1v = b1z; q2u = b2y; q2v = b2z;
    } else if (ay >= az) {
        p0u = a0x; p0v = a0z; p1u = a1x; p1v = a1z; p2u = a2x; p2v = a2z;
        q0u = b0x; q0v = b0z; q1u = b1x; q1v = b1z; q2u = b2x; q2v = b2z;
    } else {
        p0u = a0x; p0v = a0y; p1u = a1x; p1v = a1y; p2u = a2x; p2v = a2y;
        q0u = b0x; q0v = b0y; q1u = b1x; q1v = b1y; q2u = b2x; q2v = b2y;
    }
    if (ptInTri2D(p0u, p0v, q0u, q0v, q1u, q1v, q2u, q2v)) return true;
    if (ptInTri2D(q0u, q0v, p0u, p0v, p1u, p1v, p2u, p2v)) return true;
    const pe = [[p0u, p0v, p1u, p1v], [p1u, p1v, p2u, p2v], [p2u, p2v, p0u, p0v]];
    const qe = [[q0u, q0v, q1u, q1v], [q1u, q1v, q2u, q2v], [q2u, q2v, q0u, q0v]];
    for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++) {
            if (segSeg2D(pe[i][0], pe[i][1], pe[i][2], pe[i][3], qe[j][0], qe[j][1], qe[j][2], qe[j][3])) return true;
        }
    }
    return false;
}

function triTriIntersect(pos, faces, f1, f2) {
    const i0 = faces[f1 * 3], i1 = faces[f1 * 3 + 1], i2 = faces[f1 * 3 + 2];
    const j0 = faces[f2 * 3], j1 = faces[f2 * 3 + 1], j2 = faces[f2 * 3 + 2];
    if (i0 === j0 || i0 === j1 || i0 === j2 || i1 === j0 || i1 === j1 || i1 === j2 || i2 === j0 || i2 === j1 || i2 === j2) {
        return false;
    }
    const a0x = pos[i0 * 3], a0y = pos[i0 * 3 + 1], a0z = pos[i0 * 3 + 2];
    const a1x = pos[i1 * 3], a1y = pos[i1 * 3 + 1], a1z = pos[i1 * 3 + 2];
    const a2x = pos[i2 * 3], a2y = pos[i2 * 3 + 1], a2z = pos[i2 * 3 + 2];
    const b0x = pos[j0 * 3], b0y = pos[j0 * 3 + 1], b0z = pos[j0 * 3 + 2];
    const b1x = pos[j1 * 3], b1y = pos[j1 * 3 + 1], b1z = pos[j1 * 3 + 2];
    const b2x = pos[j2 * 3], b2y = pos[j2 * 3 + 1], b2z = pos[j2 * 3 + 2];

    // Plane of T2 rejection
    const e1x = b1x - b0x, e1y = b1y - b0y, e1z = b1z - b0z;
    const e2x = b2x - b0x, e2y = b2y - b0y, e2z = b2z - b0z;
    const n2x = e1y * e2z - e1z * e2y;
    const n2y = e1z * e2x - e1x * e2z;
    const n2z = e1x * e2y - e1y * e2x;
    const n2Len = Math.hypot(n2x, n2y, n2z);
    if (n2Len < 1e-12) return false;
    const da0 = (a0x - b0x) * n2x + (a0y - b0y) * n2y + (a0z - b0z) * n2z;
    const da1 = (a1x - b0x) * n2x + (a1y - b0y) * n2y + (a1z - b0z) * n2z;
    const da2 = (a2x - b0x) * n2x + (a2y - b0y) * n2y + (a2z - b0z) * n2z;
    const eps2 = 1e-8 * n2Len;
    if ((da0 > eps2 && da1 > eps2 && da2 > eps2) || (da0 < -eps2 && da1 < -eps2 && da2 < -eps2)) return false;

    // Plane of T1 rejection
    const f1x = a1x - a0x, f1y = a1y - a0y, f1z = a1z - a0z;
    const f2x = a2x - a0x, f2y = a2y - a0y, f2z = a2z - a0z;
    const n1x = f1y * f2z - f1z * f2y;
    const n1y = f1z * f2x - f1x * f2z;
    const n1z = f1x * f2y - f1y * f2x;
    const n1Len = Math.hypot(n1x, n1y, n1z);
    if (n1Len < 1e-12) return false;
    const db0 = (b0x - a0x) * n1x + (b0y - a0y) * n1y + (b0z - a0z) * n1z;
    const db1 = (b1x - a0x) * n1x + (b1y - a0y) * n1y + (b1z - a0z) * n1z;
    const db2 = (b2x - a0x) * n1x + (b2y - a0y) * n1y + (b2z - a0z) * n1z;
    const eps1 = 1e-8 * n1Len;
    if ((db0 > eps1 && db1 > eps1 && db2 > eps1) || (db0 < -eps1 && db1 < -eps1 && db2 < -eps1)) return false;

    // Coplanar case
    if (Math.abs(da0) <= eps2 && Math.abs(da1) <= eps2 && Math.abs(da2) <= eps2) {
        return coplanarTriTri(
            a0x, a0y, a0z, a1x, a1y, a1z, a2x, a2y, a2z,
            b0x, b0y, b0z, b1x, b1y, b1z, b2x, b2y, b2z,
            n2x, n2y, n2z
        );
    }

    // Edge-triangle intersection tests (necessary & sufficient for non-coplanar triangles)
    if (segTriIntersect(a0x, a0y, a0z, a1x, a1y, a1z, b0x, b0y, b0z, b1x, b1y, b1z, b2x, b2y, b2z)) return true;
    if (segTriIntersect(a1x, a1y, a1z, a2x, a2y, a2z, b0x, b0y, b0z, b1x, b1y, b1z, b2x, b2y, b2z)) return true;
    if (segTriIntersect(a2x, a2y, a2z, a0x, a0y, a0z, b0x, b0y, b0z, b1x, b1y, b1z, b2x, b2y, b2z)) return true;
    if (segTriIntersect(b0x, b0y, b0z, b1x, b1y, b1z, a0x, a0y, a0z, a1x, a1y, a1z, a2x, a2y, a2z)) return true;
    if (segTriIntersect(b1x, b1y, b1z, b2x, b2y, b2z, a0x, a0y, a0z, a1x, a1y, a1z, a2x, a2y, a2z)) return true;
    if (segTriIntersect(b2x, b2y, b2z, b0x, b0y, b0z, a0x, a0y, a0z, a1x, a1y, a1z, a2x, a2y, a2z)) return true;
    return false;
}

function countSelfIntersections(pos, faces, F) {
    const loX = new Float32Array(F), loY = new Float32Array(F), loZ = new Float32Array(F);
    const hiX = new Float32Array(F), hiY = new Float32Array(F), hiZ = new Float32Array(F);
    let sumExt = 0;
    for (let f = 0; f < F; f++) {
        const i0 = faces[f * 3] * 3, i1 = faces[f * 3 + 1] * 3, i2 = faces[f * 3 + 2] * 3;
        const x0 = Math.min(pos[i0], pos[i1], pos[i2]), x1 = Math.max(pos[i0], pos[i1], pos[i2]);
        const y0 = Math.min(pos[i0 + 1], pos[i1 + 1], pos[i2 + 1]), y1 = Math.max(pos[i0 + 1], pos[i1 + 1], pos[i2 + 1]);
        const z0 = Math.min(pos[i0 + 2], pos[i1 + 2], pos[i2 + 2]), z1 = Math.max(pos[i0 + 2], pos[i1 + 2], pos[i2 + 2]);
        loX[f] = x0; loY[f] = y0; loZ[f] = z0;
        hiX[f] = x1; hiY[f] = y1; hiZ[f] = z1;
        sumExt += Math.max(x1 - x0, y1 - y0, z1 - z0);
    }
    const cell = Math.max((sumExt / Math.max(1, F)) * 1.5, 0.01);
    const invCell = 1.0 / cell;

    const cLoX = new Int32Array(F), cLoY = new Int32Array(F), cLoZ = new Int32Array(F);
    const grid = new Map();
    for (let f = 0; f < F; f++) {
        const x0 = Math.floor(loX[f] * invCell), x1 = Math.floor(hiX[f] * invCell);
        const y0 = Math.floor(loY[f] * invCell), y1 = Math.floor(hiY[f] * invCell);
        const z0 = Math.floor(loZ[f] * invCell), z1 = Math.floor(hiZ[f] * invCell);
        cLoX[f] = x0; cLoY[f] = y0; cLoZ[f] = z0;
        for (let iz = z0; iz <= z1; iz++) {
            for (let iy = y0; iy <= y1; iy++) {
                for (let ix = x0; ix <= x1; ix++) {
                    const key = `${ix},${iy},${iz}`;
                    let arr = grid.get(key);
                    if (!arr) { arr = []; grid.set(key, arr); }
                    arr.push(f);
                }
            }
        }
    }

    let count = 0;
    for (const [key, arr] of grid) {
        const m = arr.length;
        if (m < 2) continue;
        const parts = key.split(",");
        const cx = +parts[0], cy = +parts[1], cz = +parts[2];
        for (let i = 0; i < m; i++) {
            const f1 = arr[i];
            for (let j = i + 1; j < m; j++) {
                const f2 = arr[j];
                // Test each AABB-overlapping pair exactly once at its minimum shared cell
                if (Math.max(cLoX[f1], cLoX[f2]) !== cx ||
                    Math.max(cLoY[f1], cLoY[f2]) !== cy ||
                    Math.max(cLoZ[f1], cLoZ[f2]) !== cz) continue;
                if (hiX[f1] < loX[f2] || hiX[f2] < loX[f1] ||
                    hiY[f1] < loY[f2] || hiY[f2] < loY[f1] ||
                    hiZ[f1] < loZ[f2] || hiZ[f2] < loZ[f1]) continue;
                if (triTriIntersect(pos, faces, f1, f2)) count++;
            }
        }
    }
    return count;
}

function inspectPositions(pos) {
    let nanInf = 0;
    let minY = Infinity;
    for (let i = 0; i < pos.length; i++) {
        const v = pos[i];
        if (!Number.isFinite(v)) nanInf++;
        else if (i % 3 === 1 && v < minY) minY = v;
    }
    return { nanInf, minY };
}

// -------------------------------------------------------------------------
// Main
// -------------------------------------------------------------------------
async function createDevice(skipValidation) {
    const flags = skipValidation ? ["enable-dawn-features=skip_validation"] : [];
    const gpu = W.create(flags);
    const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
    const useF16 = adapter.features.has("shader-f16");
    const reqFeatures = [];
    if (useF16) reqFeatures.push("shader-f16");
    if (adapter.features.has("subgroups")) reqFeatures.push("subgroups");
    const device = await adapter.requestDevice({ requiredFeatures: reqFeatures });
    const errors = [];
    device.addEventListener("uncapturederror", (ev) => {
        const msg = ev.error?.message || String(ev.error);
        errors.push(msg);
        console.error("[Dawn WebGPU Error]", msg);
    });
    return { gpu, device, useF16, errors };
}

const mesh = await loadManipulationAsset(new URL(`manipulation_${size}.nedo`, vendor));
const lerp = (a, b, s) => a.map((v, i) => v + (b[i] - v) * s);

async function runFold(device, solver, { collectQuality }) {
    const dt = solver.params.timestep;
    substepDt = dt;
    const frameDt = SUB * dt;

    // Optional dispatch counter hook (only active during a single mid-carry substep in the quality pass)
    let countingDispatches = false;
    let dispatchCount = 0;
    let origCE = null;
    if (collectQuality) {
        origCE = device.createCommandEncoder.bind(device);
        device.createCommandEncoder = (d) => {
            const enc = origCE(d);
            if (!countingDispatches) return enc;
            const obp = enc.beginComputePass.bind(enc);
            enc.beginComputePass = (pd) => {
                const p = obp(pd);
                const dw = p.dispatchWorkgroups.bind(p);
                const di = p.dispatchWorkgroupsIndirect.bind(p);
                p.dispatchWorkgroups = (...a) => { dispatchCount++; return dw(...a); };
                p.dispatchWorkgroupsIndirect = (...a) => { dispatchCount++; return di(...a); };
                return p;
            };
            return enc;
        };
    }

    solver.grab.active = false;
    solver.uploadUniforms();
    solver.reset();
    await device.queue.onSubmittedWorkDone();

    const phases = [];
    let midCarryDispatches = 0;

    const runPhase = async (name, nFrames, onFrame, isCarry = false) => {
        let maxGradRms = 0;
        let vtOvf = false;
        let eeOvf = false;
        let t0 = 0;
        const midFrame = Math.floor(nFrames / 2);

        for (let f = 0; f < nFrames; f++) {
            onFrame?.(f / nFrames);
            if (!collectQuality && f === 0) {
                await device.queue.onSubmittedWorkDone();
                t0 = performance.now();
            }
            if (collectQuality && isCarry && f === midFrame) {
                // Count dispatches on one representative mid-carry substep
                await device.queue.onSubmittedWorkDone();
                dispatchCount = 0;
                countingDispatches = true;
                solver.advanceSteps(K, 1, false);
                countingDispatches = false;
                midCarryDispatches = dispatchCount;
                solver.advanceSteps((SUB - 1) * K, SUB - 1, true);
            } else {
                const wantRb = collectQuality ? true : (f === nFrames - 1);
                solver.advanceSteps(SUB * K, SUB, wantRb);
            }
            if (collectQuality) {
                while (solver.readbackPending) await new Promise((r) => setTimeout(r, 0));
                const d = solver.latestDiag;
                if (d.gradRms > maxGradRms) maxGradRms = d.gradRms;
                if (d.vtOverflow) vtOvf = true;
                if (d.eeOverflow) eeOvf = true;
            }
        }
        await device.queue.onSubmittedWorkDone();
        const us = collectQuality ? NaN : ((performance.now() - t0) * 1000) / (SUB * nFrames);
        while (solver.readbackPending) await new Promise((r) => setTimeout(r, 0));
        const d = solver.latestDiag;

        let quality = null;
        if (collectQuality) {
            const pos = await solver.readPositions();
            const { nanInf, minY } = inspectPositions(pos);
            const selfInt = countSelfIntersections(pos, mesh.surfaceFacesGlobal, mesh.surfaceFaceCount);
            quality = {
                selfInt,
                maxGradRms,
                vtOvf,
                eeOvf,
                nanInf,
                minY,
                vt: d.vtPairs,
                ee: d.eePairs,
                speed: d.maxSpeed,
            };
        }
        phases.push({ name, nFrames, us, quality });
    };

    await runPhase("settle (resting)", 30);

    // Grab the +x-most vertex (exact match to fold.mjs)
    const pos0 = await solver.readPositions();
    let gv = 0;
    for (let i = 0; i < pos0.length / 3; i++) if (pos0[3 * i] > pos0[3 * gv]) gv = i;
    const p0 = [pos0[3 * gv], pos0[3 * gv + 1], pos0[3 * gv + 2]];
    let xmin = Infinity;
    for (let i = 0; i < pos0.length / 3; i++) xmin = Math.min(xmin, pos0[3 * i]);

    Object.assign(solver.grab, {
        active: true,
        vertex: gv,
        stiffness: Math.max(12, 59400 / mesh.vertexCount),
        radius: 0.018,
        target: [...p0],
    });
    solver.uploadUniforms();

    const up = [p0[0], p0[1] + 0.25, p0[2]];
    const over = [xmin + 0.05, p0[1] + 0.25, p0[2]];
    const down = [xmin + 0.05, p0[1] + 0.02, p0[2]];
    const leg = async (name, a, b, isCarry = false, speed = 0.6) => {
        const n = Math.max(1, Math.round(Math.hypot(...b.map((v, i) => v - a[i])) / speed / frameDt));
        await runPhase(name, n, (s) => solver.setGrabTarget(...lerp(a, b, s + 1 / n)), isCarry);
    };

    await leg("lift corner 25 cm", p0, up);
    await leg("carry across shirt", up, over, true);
    await leg("lower onto far side", over, down);
    await runPhase("hold folded", 15);
    solver.grab.active = false;
    solver.uploadUniforms();
    await runPhase("release + settle", 45);

    if (origCE) device.createCommandEncoder = origCE;
    return { phases, gv, span: p0[0] - xmin, midCarryDispatches };
}

// 1. Quality pass with WebGPU validation ON (catches browser-breaking usage/binding errors)
const valCtx = await createDevice(false);
const weights = await loadWeightsAsset(new URL(valCtx.useF16 ? "weights_9d_f16.nedo" : "weights_9d.nedo", vendor));
const valSolver = await DualEngineSolver.create(valCtx.device, mesh, weights);
valSolver.setEngine("cblbfgs");
valSolver.params.iterations = K;
valSolver.uploadUniforms();

const qualRun = await runFold(valCtx.device, valSolver, { collectQuality: true });
await valCtx.device.queue.onSubmittedWorkDone();
await new Promise((r) => setTimeout(r, 50));
if (valCtx.errors.length > 0) {
    console.error(`FAIL: ${valCtx.errors.length} WebGPU validation error(s) during quality pass!`);
    process.exit(1);
}
valSolver.destroy();
valCtx.device.destroy();

// 2. Timing runs with skip_validation for clean GPU compute throughput
const timeCtx = await createDevice(true);
const timeSolver = await DualEngineSolver.create(timeCtx.device, mesh, weights);
timeSolver.setEngine("cblbfgs");
timeSolver.params.iterations = K;
timeSolver.uploadUniforms();

// Warm up pipelines
timeSolver.reset();
for (let i = 0; i < 3; i++) timeSolver.advanceSteps(SUB * K, SUB, false);
await timeCtx.device.queue.onSubmittedWorkDone();

const timingRuns = [];
for (let r = 0; r < TIMING_RUNS; r++) {
    timingRuns.push(await runFold(timeCtx.device, timeSolver, { collectQuality: false }));
}
if (timeCtx.errors.length > 0) {
    console.error(`FAIL: ${timeCtx.errors.length} WebGPU error(s) during timing runs!`);
    process.exit(1);
}

console.log(`Shirt ${size} (${mesh.vertexCount} verts, ${mesh.surfaceFaceCount} tris), K=${K}, 10 substeps/frame, median of ${TIMING_RUNS} timing runs`);
console.log(`Grabbed vertex ${qualRun.gv}, fold span ${qualRun.span.toFixed(2)} m, table top Y=${TABLE_TOP_Y.toFixed(3)} m`);
console.log(`Dispatches/substep (mid-carry): ${qualRun.midCarryDispatches}, WebGPU validation: PASS (0 errors)`);
console.log("phase                    us/sub    RTF   selfInt  maxGradRMS   ovf(vt/ee)  NaN   minY(vsTbl)   vt/ee");
for (let i = 0; i < qualRun.phases.length; i++) {
    const q = qualRun.phases[i].quality;
    const ts = timingRuns.map((r) => r.phases[i].us).sort((a, b) => a - b);
    const medUs = ts[Math.floor(ts.length / 2)];
    const rtf = (substepDt * 1e6) / medUs; // real-time factor
    const minYDelta = q.minY - TABLE_TOP_Y;
    const ovfStr = `${q.vtOvf ? 1 : 0}/${q.eeOvf ? 1 : 0}`;
    console.log(
        `${qualRun.phases[i].name.padEnd(24)} ${medUs.toFixed(0).padStart(6)} ${(rtf.toFixed(1) + "x").padStart(6)} ` +
        `${String(q.selfInt).padStart(9)}  ${q.maxGradRms.toExponential(2).padStart(10)}   ${ovfStr.padStart(10)}  ` +
        `${String(q.nanInf).padStart(3)}  ${q.minY.toFixed(4)}(${minYDelta >= 0 ? "+" : ""}${minYDelta.toFixed(4)}) ` +
        `${String(q.vt).padStart(5)}/${String(q.ee).padEnd(5)}`
    );
}

timeSolver.destroy();
timeCtx.device.destroy();
// Keep gpu handles referenced until exit (Dawn GC pitfall)
void valCtx.gpu;
void timeCtx.gpu;
process.exit(0);
