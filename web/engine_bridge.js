// =========================================================================
// DualEngineSolver: swaps cleanly between our full CUDA-architecture pure-WGSL
// solver (Two-Level Additive SPD Preconditioned CB-LBFGS M=6 + 16^3 spatial
// hash + incremental GPU SE(3) rigid recentering + two-level narrowband +
// undirected EE + exact DAT + fused gather/vertex-energy) and NeDO's published
// WebGPU GNN backend across ALL 3 scenes.
// =========================================================================

import { DEFAULT_SIM_PARAMS, NedoSolver } from "./vendor/nedo_solver.js";
import { c as sphereAngleAtTime, t as getNedoPipelines } from "./vendor/nedo_runtime.js";

const cblbfgsPipelineCache = new WeakMap();
const bpPipelineCache = new WeakMap();
let cachedCbWgsl = null;
let cachedBpWgsl = null;

async function loadWgslText(relPath) {
    const url = new URL(relPath, import.meta.url);
    if (typeof process !== "undefined" && process.versions?.node) {
        const fs = await import("node:fs");
        return fs.readFileSync(url, "utf8");
    }
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`Failed to fetch ${relPath}: HTTP ${resp.status}`);
    return resp.text();
}

async function compileModule(device, label, code) {
    const mod = device.createShaderModule({ label, code });
    const info = await mod.getCompilationInfo();
    for (const msg of info.messages) {
        if (msg.type === "error") {
            throw new Error(`${label} compile error (L${msg.lineNum}:${msg.linePos}): ${msg.message}`);
        }
    }
    return mod;
}

async function getCblbfgsPipelines(device) {
    let cached = cblbfgsPipelineCache.get(device);
    if (!cached) {
        cached = (async () => {
            if (!cachedCbWgsl) cachedCbWgsl = await loadWgslText("./shaders/cblbfgs.wgsl");
            const mod = await compileModule(device, "cblbfgs_wgsl", cachedCbWgsl);
            const mk = (ep) =>
                device.createComputePipelineAsync({
                    label: ep,
                    layout: "auto",
                    compute: { module: mod, entryPoint: ep },
                });
            const [
                pTetGradHdiag,
                pContactVTEEGradHdiag,
                pGatherVeTet,
                pGatherVeShell,
                pRmsPartial,
                pFinishSolve,
                pTlSmoothGhP1,
                pTlSmoothGhP2,
                pTlSmooth,
                pTlSmoothPost,
                pTlIter0Pre,
                pTlReduce,
                pTlApplyPre,
            ] = await Promise.all([
                mk("cb_tet_grad_hdiag"),
                mk("cb_contact_vtee_grad_hdiag"),
                mk("cb_gather_ve_tet"),
                mk("cb_gather_ve_shell"),
                mk("cb_rms_partial"),
                mk("cblbfgs_finish_solve"),
                mk("cb_tl_smooth_gh_p1"),
                mk("cb_tl_smooth_gh_p2"),
                mk("cb_tl_smooth_step"),
                mk("cb_tl_smooth_post"),
                mk("cb_tl_iter0_pre"),
                mk("cb_tl_reduce"),
                mk("cb_tl_apply_pre"),
            ]);
            return {
                pTetGradHdiag,
                pContactVTEEGradHdiag,
                pGatherVeTet,
                pGatherVeShell,
                pRmsPartial,
                pFinishSolve,
                pTlSmoothGhP1,
                pTlSmoothGhP2,
                pTlSmooth,
                pTlSmoothPost,
                pTlIter0Pre,
                pTlReduce,
                pTlApplyPre,
            };
        })();
        cblbfgsPipelineCache.set(device, cached);
    }
    return cached;
}

async function getBroadphasePipelines(device) {
    let cached = bpPipelineCache.get(device);
    if (!cached) {
        cached = (async () => {
            if (!cachedBpWgsl) cachedBpWgsl = await loadWgslText("./shaders/broadphase.wgsl");
            const mod = await compileModule(device, "broadphase_wgsl", cachedBpWgsl);

            const mkBGL = (label, types) =>
                device.createBindGroupLayout({
                    label,
                    entries: types.map((type, binding) => ({
                        binding,
                        visibility: GPUShaderStage.COMPUTE,
                        buffer: { type },
                    })),
                });
            const mkPL = (label, bgl) => device.createPipelineLayout({ label, bindGroupLayouts: [bgl] });

            const U = "uniform";
            const RO = "read-only-storage";
            const RW = "storage";

            const bglSe3 = mkBGL("bp_bgl_se3", [U, RO, RO, RO, RW, RW, RW, RW]);
            const bglSe3Ind = mkBGL("bp_bgl_se3_ind", [U, RW, RW]);
            const bglHash = mkBGL("bp_bgl_hash", [U, RO, RO, RW, RW, RW, RW]);
            const bglQuery = mkBGL("bp_bgl_query", [U, RO, RO, RO, RO, RW, RW]);
            const bglNb = mkBGL("bp_bgl_nb", [U, RO, RO, RO, RW, RW, RW]);
            const bglNbInd = mkBGL("bp_bgl_nb_ind", [U, RO, RO, RO, RW, RW, RW, RW]);
            const bglCompact = mkBGL("bp_bgl_compact", [U, RO, RO, RO, RW, RW]);
            const bglFin = mkBGL("bp_bgl_fin", [U, RW, RW, RW]);
            const bglDat = mkBGL("bp_bgl_dat", [U, RO, RO, RO, RO, RO, RW]);
            const bglCm = mkBGL("bp_bgl_cm", [U, RO, RW, RW, RW, RO, RW]);

            const plSe3 = mkPL("bp_pl_se3", bglSe3);
            const plSe3Ind = mkPL("bp_pl_se3_ind", bglSe3Ind);
            const plHash = mkPL("bp_pl_hash", bglHash);
            const plQuery = mkPL("bp_pl_query", bglQuery);
            const plNb = mkPL("bp_pl_nb", bglNb);
            const plNbInd = mkPL("bp_pl_nb_ind", bglNbInd);
            const plCompact = mkPL("bp_pl_compact", bglCompact);
            const plFin = mkPL("bp_pl_fin", bglFin);
            const plDat = mkPL("bp_pl_dat", bglDat);
            const plCm = mkPL("bp_pl_cm", bglCm);

            const mk = (ep, layout) =>
                device.createComputePipelineAsync({
                    label: ep,
                    layout,
                    compute: { module: mod, entryPoint: ep },
                });

            const [
                pStepPrepReset,
                pSe3MeansCheck,
                pSe3Decide,
                pSe3Cov,
                pSe3Polar,
                pSe3Bounds,
                pSe3Verify,
                pSe3Commit,
                pSetOuterIndirect,
                pHashPrep,
                pHashKeysHist,
                pHashPrefixFused,
                pHashScatter,
                pHashQueryVTEE,
                pHashFinAndSetNb,
                pNbPrepBuild,
                pNbPrepExpand,
                pNbBuildAabbs,
                pNbCompactVTEE,
                pNbFinalize,
                pDatTruncVTEE,
                pPredInitDisp,
                pCommitAndCheck,
            ] = await Promise.all([
                mk("bp_step_prep_reset", plSe3),
                mk("bp_se3_means_check", plSe3),
                mk("bp_se3_decide", plSe3Ind),
                mk("bp_se3_cov", plSe3),
                mk("bp_se3_polar", plSe3),
                mk("bp_se3_bounds", plSe3),
                mk("bp_se3_verify", plSe3),
                mk("bp_se3_commit", plSe3),
                mk("bp_set_outer_indirect", plSe3Ind),
                mk("bp_hash_prep", plHash),
                mk("bp_hash_keys_hist", plHash),
                mk("bp_hash_prefix_fused", plHash),
                mk("bp_hash_scatter", plHash),
                mk("bp_hash_query_vtee", plQuery),
                mk("bp_hash_fin_and_set_nb", plNbInd),
                mk("bp_nb_prep_build", plNb),
                mk("bp_nb_prep_expand", plNb),
                mk("bp_nb_build_aabbs", plNb),
                mk("bp_nb_compact_vtee", plCompact),
                mk("bp_nb_finalize", plFin),
                mk("bp_dat_trunc_vtee", plDat),
                mk("bp_pred_init_disp", plCm),
                mk("bp_commit_and_check", plCm),
            ]);

            return {
                bglSe3, bglSe3Ind, bglHash, bglQuery, bglNb, bglNbInd, bglCompact, bglFin, bglDat, bglCm,
                pStepPrepReset, pSe3MeansCheck, pSe3Decide, pSe3Cov, pSe3Polar,
                pSe3Bounds, pSe3Verify, pSe3Commit, pSetOuterIndirect,
                pHashPrep, pHashKeysHist, pHashPrefixFused, pHashScatter, pHashQueryVTEE,
                pHashFinAndSetNb, pNbPrepBuild, pNbPrepExpand, pNbBuildAabbs,
                pNbCompactVTEE, pNbFinalize, pDatTruncVTEE, pPredInitDisp, pCommitAndCheck,
            };
        })();
        bpPipelineCache.set(device, cached);
    }
    return cached;
}

// -------------------------------------------------------------------------
// Host CSR Contact Filter Builder (exact match to benchmarks/scenes.hpp!)
// -------------------------------------------------------------------------
function ptTriDistSq(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz) {
    const abx = bx - ax, aby = by - ay, abz = bz - az;
    const acx = cx - ax, acy = cy - ay, acz = cz - az;
    const apx = px - ax, apy = py - ay, apz = pz - az;
    const d1 = abx * apx + aby * apy + abz * apz;
    const d2 = acx * apx + acy * apy + acz * apz;
    if (d1 <= 0 && d2 <= 0) return apx * apx + apy * apy + apz * apz;
    const bpx = px - bx, bpy = py - by, bpz = pz - bz;
    const d3 = abx * bpx + aby * bpy + abz * bpz;
    const d4 = acx * bpx + acy * bpy + acz * bpz;
    if (d3 >= 0 && d4 <= d3) return bpx * bpx + bpy * bpy + bpz * bpz;
    const vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) {
        const v = d1 / (d1 - d3);
        const dx = px - (ax + abx * v), dy = py - (ay + aby * v), dz = pz - (az + abz * v);
        return dx * dx + dy * dy + dz * dz;
    }
    const cpx = px - cx, cpy = py - cy, cpz = pz - cz;
    const d5 = abx * cpx + aby * cpy + abz * cpz;
    const d6 = acx * cpx + acy * cpy + acz * cpz;
    if (d6 >= 0 && d5 <= d6) return cpx * cpx + cpy * cpy + cpz * cpz;
    const vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) {
        const w = d2 / (d2 - d6);
        const dx = px - (ax + acx * w), dy = py - (ay + acy * w), dz = pz - (az + acz * w);
        return dx * dx + dy * dy + dz * dz;
    }
    const va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
        const w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        const dx = px - (bx + (cx - bx) * w), dy = py - (by + (cy - by) * w), dz = pz - (bz + (cz - bz) * w);
        return dx * dx + dy * dy + dz * dz;
    }
    const denom = 1.0 / (va + vb + vc);
    const v = vb * denom, w = vc * denom;
    const dx = px - (ax + abx * v + acx * w);
    const dy = py - (ay + aby * v + acy * w);
    const dz = pz - (az + abz * v + acz * w);
    return dx * dx + dy * dy + dz * dz;
}

function segSegDistSq(p1x, p1y, p1z, q1x, q1y, q1z, p2x, p2y, p2z, q2x, q2y, q2z) {
    const d1x = q1x - p1x, d1y = q1y - p1y, d1z = q1z - p1z;
    const d2x = q2x - p2x, d2y = q2y - p2y, d2z = q2z - p2z;
    const rx = p1x - p2x, ry = p1y - p2y, rz = p1z - p2z;
    const a = d1x * d1x + d1y * d1y + d1z * d1z;
    const e = d2x * d2x + d2y * d2y + d2z * d2z;
    const f = d2x * rx + d2y * ry + d2z * rz;
    let s = 0, t = 0;
    if (a <= 1e-18 && e <= 1e-18) return rx * rx + ry * ry + rz * rz;
    if (a <= 1e-18) {
        t = Math.max(0, Math.min(1, f / e));
    } else {
        const c = d1x * rx + d1y * ry + d1z * rz;
        if (e <= 1e-18) {
            s = Math.max(0, Math.min(1, -c / a));
        } else {
            const b = d1x * d2x + d1y * d2y + d1z * d2z;
            const denom = a * e - b * b;
            s = denom > 1e-18 ? Math.max(0, Math.min(1, (b * f - c * e) / denom)) : 0.5;
            t = (b * s + f) / e;
            if (t < 0) { t = 0; s = Math.max(0, Math.min(1, -c / a)); }
            else if (t > 1) { t = 1; s = Math.max(0, Math.min(1, (b - c) / a)); }
        }
    }
    const dx = (p1x + d1x * s) - (p2x + d2x * t);
    const dy = (p1y + d1y * s) - (p2y + d2y * t);
    const dz = (p1z + d1z * s) - (p2z + d2z * t);
    return dx * dx + dy * dy + dz * dz;
}

function buildContactFilters(mesh, rings, restExclRadius) {
    const V = mesh.vertexCount;
    const F = mesh.surfaceFaceCount;
    const E = mesh.surfaceEdgeCount;
    const faces = mesh.surfaceFacesGlobal;
    const edges = mesh.surfaceEdgesGlobal;
    const rest = mesh.restPositions;

    const adj = Array.from({ length: V }, () => []);
    const vToF = Array.from({ length: V }, () => []);
    const vToE = Array.from({ length: V }, () => []);

    for (let e = 0; e < E; e++) {
        const a = edges[e * 2], b = edges[e * 2 + 1];
        adj[a].push(b); adj[b].push(a);
        vToE[a].push(e); vToE[b].push(e);
    }
    for (let f = 0; f < F; f++) {
        const a = faces[f * 3], b = faces[f * 3 + 1], c = faces[f * 3 + 2];
        vToF[a].push(f); vToF[b].push(f); vToF[c].push(f);
    }

    const hops = Math.max(0, rings - 1);
    const vtRows = Array.from({ length: V }, () => new Set());
    const eeRows = Array.from({ length: E }, () => new Set());

    if (hops > 0) {
        const visited = new Int32Array(V).fill(-1);
        const near = Array.from({ length: V }, () => null);
        for (let v = 0; v < V; v++) {
            if (vToE[v].length === 0 && vToF[v].length === 0) continue;
            visited[v] = v;
            const list = [v];
            let frontier = [v];
            for (let h = 0; h < hops; h++) {
                const next = [];
                for (let fi = 0; fi < frontier.length; fi++) {
                    const nb = adj[frontier[fi]];
                    for (let ni = 0; ni < nb.length; ni++) {
                        const w = nb[ni];
                        if (visited[w] !== v) {
                            visited[w] = v;
                            list.push(w);
                            next.push(w);
                        }
                    }
                }
                frontier = next;
            }
            near[v] = list;
        }

        for (let v = 0; v < V; v++) {
            const list = near[v];
            if (!list) continue;
            const row = vtRows[v];
            for (let i = 0; i < list.length; i++) {
                const fl = vToF[list[i]];
                for (let j = 0; j < fl.length; j++) {
                    const f = fl[j];
                    if (faces[f * 3] === v || faces[f * 3 + 1] === v || faces[f * 3 + 2] === v) continue;
                    row.add(f);
                }
            }
        }
        for (let e = 0; e < E; e++) {
            const a = edges[e * 2], b = edges[e * 2 + 1];
            const row = eeRows[e];
            for (const endV of [a, b]) {
                const list = near[endV];
                if (!list) continue;
                for (let i = 0; i < list.length; i++) {
                    const el = vToE[list[i]];
                    for (let j = 0; j < el.length; j++) {
                        const oe = el[j];
                        if (oe <= e) continue;
                        const oa = edges[oe * 2], ob = edges[oe * 2 + 1];
                        if (a === oa || a === ob || b === oa || b === ob) continue;
                        row.add(oe);
                    }
                }
            }
        }
    }

    if (restExclRadius > 0 && F > 0 && E > 0) {
        const r = restExclRadius;
        const r2 = r * r;
        let sumEl = 0;
        for (let e = 0; e < E; e++) {
            const a = edges[e * 2] * 3, b = edges[e * 2 + 1] * 3;
            sumEl += Math.hypot(rest[b] - rest[a], rest[b + 1] - rest[a + 1], rest[b + 2] - rest[a + 2]);
        }
        const cell = Math.max(r, (sumEl / E) * 1.5);
        const invCell = 1.0 / cell;
        const keyOf = (ix, iy, iz) => `${ix},${iy},${iz}`;

        const fgrid = new Map();
        for (let f = 0; f < F; f++) {
            const a = faces[f * 3] * 3, b = faces[f * 3 + 1] * 3, c = faces[f * 3 + 2] * 3;
            const x0 = Math.floor((Math.min(rest[a], rest[b], rest[c]) - r) * invCell);
            const x1 = Math.floor((Math.max(rest[a], rest[b], rest[c]) + r) * invCell);
            const y0 = Math.floor((Math.min(rest[a + 1], rest[b + 1], rest[c + 1]) - r) * invCell);
            const y1 = Math.floor((Math.max(rest[a + 1], rest[b + 1], rest[c + 1]) + r) * invCell);
            const z0 = Math.floor((Math.min(rest[a + 2], rest[b + 2], rest[c + 2]) - r) * invCell);
            const z1 = Math.floor((Math.max(rest[a + 2], rest[b + 2], rest[c + 2]) + r) * invCell);
            for (let iz = z0; iz <= z1; iz++) {
                for (let iy = y0; iy <= y1; iy++) {
                    for (let ix = x0; ix <= x1; ix++) {
                        const k = keyOf(ix, iy, iz);
                        let arr = fgrid.get(k);
                        if (!arr) { arr = []; fgrid.set(k, arr); }
                        arr.push(f);
                    }
                }
            }
        }
        const surfIds = mesh.surfaceIds;
        for (let si = 0; si < surfIds.length; si++) {
            const v = surfIds[si];
            const px = rest[v * 3], py = rest[v * 3 + 1], pz = rest[v * 3 + 2];
            const arr = fgrid.get(keyOf(Math.floor(px * invCell), Math.floor(py * invCell), Math.floor(pz * invCell)));
            if (!arr) continue;
            const row = vtRows[v];
            for (let i = 0; i < arr.length; i++) {
                const f = arr[i];
                const i0 = faces[f * 3], i1 = faces[f * 3 + 1], i2 = faces[f * 3 + 2];
                if (v === i0 || v === i1 || v === i2 || row.has(f)) continue;
                const d2 = ptTriDistSq(
                    px, py, pz,
                    rest[i0 * 3], rest[i0 * 3 + 1], rest[i0 * 3 + 2],
                    rest[i1 * 3], rest[i1 * 3 + 1], rest[i1 * 3 + 2],
                    rest[i2 * 3], rest[i2 * 3 + 1], rest[i2 * 3 + 2]
                );
                if (d2 < r2) row.add(f);
            }
        }

        const egrid = new Map();
        for (let e = 0; e < E; e++) {
            const a = edges[e * 2] * 3, b = edges[e * 2 + 1] * 3;
            const x0 = Math.floor((Math.min(rest[a], rest[b]) - r) * invCell);
            const x1 = Math.floor((Math.max(rest[a], rest[b]) + r) * invCell);
            const y0 = Math.floor((Math.min(rest[a + 1], rest[b + 1]) - r) * invCell);
            const y1 = Math.floor((Math.max(rest[a + 1], rest[b + 1]) + r) * invCell);
            const z0 = Math.floor((Math.min(rest[a + 2], rest[b + 2]) - r) * invCell);
            const z1 = Math.floor((Math.max(rest[a + 2], rest[b + 2]) + r) * invCell);
            for (let iz = z0; iz <= z1; iz++) {
                for (let iy = y0; iy <= y1; iy++) {
                    for (let ix = x0; ix <= x1; ix++) {
                        const k = keyOf(ix, iy, iz);
                        let arr = egrid.get(k);
                        if (!arr) { arr = []; egrid.set(k, arr); }
                        arr.push(e);
                    }
                }
            }
        }
        for (const bucket of egrid.values()) {
            const m = bucket.length;
            for (let i = 0; i < m; i++) {
                const ea = bucket[i];
                const a0 = edges[ea * 2], a1 = edges[ea * 2 + 1];
                for (let j = i + 1; j < m; j++) {
                    const eb = bucket[j];
                    const b0 = edges[eb * 2], b1 = edges[eb * 2 + 1];
                    if (a0 === b0 || a0 === b1 || a1 === b0 || a1 === b1) continue;
                    const lo = ea < eb ? ea : eb;
                    const hi = ea < eb ? eb : ea;
                    if (eeRows[lo].has(hi)) continue;
                    const d2 = segSegDistSq(
                        rest[a0 * 3], rest[a0 * 3 + 1], rest[a0 * 3 + 2],
                        rest[a1 * 3], rest[a1 * 3 + 1], rest[a1 * 3 + 2],
                        rest[b0 * 3], rest[b0 * 3 + 1], rest[b0 * 3 + 2],
                        rest[b1 * 3], rest[b1 * 3 + 1], rest[b1 * 3 + 2]
                    );
                    if (d2 < r2) eeRows[lo].add(hi);
                }
            }
        }
    }

    const vtFiltOff = new Uint32Array(V + 1);
    let vtTotal = 0;
    for (let v = 0; v < V; v++) { vtTotal += vtRows[v].size; vtFiltOff[v + 1] = vtTotal; }
    const vtFiltTgt = new Uint32Array(Math.max(1, vtTotal));
    let cur = 0;
    for (let v = 0; v < V; v++) {
        if (vtRows[v].size === 0) continue;
        const arr = Array.from(vtRows[v]).sort((a, b) => a - b);
        vtFiltTgt.set(arr, cur);
        cur += arr.length;
    }

    const eeFiltOff = new Uint32Array(E + 1);
    let eeTotal = 0;
    for (let e = 0; e < E; e++) { eeTotal += eeRows[e].size; eeFiltOff[e + 1] = eeTotal; }
    const eeFiltTgt = new Uint32Array(Math.max(1, eeTotal));
    cur = 0;
    for (let e = 0; e < E; e++) {
        if (eeRows[e].size === 0) continue;
        const arr = Array.from(eeRows[e]).sort((a, b) => a - b);
        eeFiltTgt.set(arr, cur);
        cur += arr.length;
    }

    return { vtFiltOff, vtFiltTgt, eeFiltOff, eeFiltTgt };
}

function makeBuf(device, size, usage, label, initData) {
    const aligned = Math.max(16, (size + 3) & ~3);
    const buf = device.createBuffer({ label, size: aligned, usage });
    if (initData) device.queue.writeBuffer(buf, 0, initData);
    return buf;
}

const MAX_CONTRIBS = 262144;
// bpIndirect byte offsets (matching broadphase.wgsl):
const BP_IND_HASH_PREP  = 0;
const BP_IND_HASH_PRIM  = 16;
const BP_IND_PREFIX_2   = 32;
const BP_IND_QUERY_VTEE = 48;
const BP_IND_NB_PREP    = 80;
const BP_IND_NB_AABBS   = 96;
const BP_IND_NB_VTEE    = 112;
const BP_IND_GRAD_VTEE  = 144;
const BP_IND_DAT_VTEE   = 160;
const BP_IND_SE3_V      = 176;
const BP_IND_SE3_1      = 192;
const BP_IND_PRED_V     = 208;
const BP_IND_PRED_DAT   = 224;

export class DualEngineSolver extends NedoSolver {
    static async create(device, mesh, weights, params = {}) {
        const scene = mesh.scene;
        const useF16 = device.features.has("shader-f16");
        const [nedoPipes, cbPipes, bpPipes] = await Promise.all([
            getNedoPipelines(device, scene, useF16),
            getCblbfgsPipelines(device),
            getBroadphasePipelines(device),
        ]);
        const solver = new DualEngineSolver(device, mesh, weights, scene, nedoPipes, cbPipes, bpPipes, params);
        globalThis.__activeDualSolver = solver;
        if (typeof globalThis.dispatchEvent === "function" && typeof CustomEvent !== "undefined") {
            globalThis.dispatchEvent(new CustomEvent("dual-solver-ready", { detail: { solver } }));
        }
        return solver;
    }

    constructor(device, mesh, weights, scene, nedoPipes, cbPipes, bpPipes, params = {}) {
        super(device, mesh, weights, scene, nedoPipes, params);
        this.cbPipes = cbPipes;
        this.bpPipes = bpPipes;
        this.isShell = "shell" in mesh;
        this.engine = globalThis.__FAST_CLOTH_DEFAULT_ENGINE || "cblbfgs";
        this.useSe3 = true;
        this._bpNeedsInit = true;

        // Generic Two-Level Additive SPD Preconditioner config (strictly SPD, w < 0.5)
        this.tlConfig = {
            p: 2,
            w: 0.45,
            c0: 0.20,
            c1: 0.80,
            volHScale: 0.35, // Opus's volumetric Hessian discount for near-isochoric tet conditioning
        };

        const V = mesh.vertexCount;
        const T = mesh.tetCount;
        const F = mesh.surfaceFaceCount;
        const E = mesh.surfaceEdgeCount;
        const SV = mesh.surfaceVertexCount;
        const RW = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
        const RO = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
        const track = (b) => (this.allBuffers.push(b), b);

        this.wgVerts32 = Math.ceil(V / 32);

        // Compute median & max surface edge length (for maxVertDisp cap + auto queryRadius)
        const edges = mesh.surfaceEdgesGlobal;
        const rest = mesh.restPositions;
        const elens = new Float32Array(E);
        for (let e = 0; e < E; e++) {
            const a = edges[e * 2] * 3;
            const b = edges[e * 2 + 1] * 3;
            elens[e] = Math.hypot(rest[b] - rest[a], rest[b + 1] - rest[a + 1], rest[b + 2] - rest[a + 2]);
        }
        elens.sort();
        const medEdge = elens.length > 0 ? elens[elens.length >> 1] : 0.01;
        this.restMaxEdge = elens.length > 0 ? elens[elens.length - 1] : 0.02;
        this.maxVertDisp = Math.max(2.0 * medEdge, 0.02);

        // Pre-allocate 7 tiny LbfgsParams uniform buffers (maxSlots = 0..6)
        // Generic step-size safety: gammaMax = 4.0 on shells (prevents resting spikes), 12.0 on tets
        this.cbGammaMax = this.isShell ? 4.0 : 12.0;
        this.cbParamsBufs = [];
        for (let ms = 0; ms <= 6; ms++) {
            const ab = new ArrayBuffer(32);
            const u32 = new Uint32Array(ab);
            const f32 = new Float32Array(ab);
            u32[0] = this.wgVerts64;
            f32[1] = 0.85;
            f32[2] = 2.0;
            f32[3] = this.cbGammaMax;
            f32[4] = this.maxVertDisp;
            u32[5] = ms;
            this.cbParamsBufs.push(
                track(makeBuf(device, 32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, `cbParams_${ms}`, ab))
            );
        }
        this.cbParamsBuf = this.cbParamsBufs[6];

        this.cbTlParamsBuf = track(makeBuf(device, 32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, "cbTlParams"));
        this.cbStateBuf = track(makeBuf(device, 128 * 4, RW, "cbState"));
        // 21 slots * 3V floats: xprev, gprev, s[0..5], y[0..5], gTilPrev, yTil[0..5]
        this.cbVecsBuf = track(makeBuf(device, 21 * V * 12, RW, "cbVecs"));
        this.cbTlBufA = track(makeBuf(device, V * 12, RW, "cbTlBufA"));
        this.cbTlBufB = track(makeBuf(device, V * 12, RW, "cbTlBufB"));
        this.cbPartialsBuf = track(makeBuf(device, this.wgVerts64 * 64 * 4, RW, "cbPartials"));
        // Packed [hdiag(6V), hdiagTil = S^p hdiag (6V)] -> zero extra storage bindings!
        this.cbHdiagBuf = track(makeBuf(device, 2 * V * 24, RW, "cbHdiag"));
        this.cbTlHdiagScratch = track(makeBuf(device, V * 24, RW, "cbTlHdiagScratch"));
        this.cbCornerGHBuf = track(makeBuf(device, Math.max(1, T) * 96, RW, "cbCornerGH"));
        this.cbContribsBuf = track(makeBuf(device, MAX_CONTRIBS * 40, GPUBufferUsage.STORAGE, "cbContribs"));

        // Packed element CSR ([vRowPtr(V+1), vCorner]) + stepAux ([restMassH(5V), cur(3V), inertial(3V), bodyContact(6V)])
        // Enables fused Gather + Vertex Energy + Body Contact in ONE pass within 8 storage buffers!
        const elemRowPtr = this.isShell ? mesh.shell.rowPtr : mesh.vTetRowPtr;
        const elemCorners = this.isShell ? mesh.shell.corners : mesh.vTetCorner;
        const elemCsrArr = new Uint32Array(elemRowPtr.length + elemCorners.length);
        elemCsrArr.set(elemRowPtr, 0);
        elemCsrArr.set(elemCorners, elemRowPtr.length);
        this.cbElemCsrBuf = track(makeBuf(device, elemCsrArr.byteLength, RO, "cbElemCsr", elemCsrArr));

        this.cbRestMassHData = new Float32Array(V * 5);
        this.cbStepAuxBuf = track(makeBuf(device, 17 * V * 4, RW, "cbStepAux"));
        this._cbLastStaticKey = "";

        // -----------------------------------------------------------------
        // CUDA-Faithful Broadphase Buffers (16^3 Hash + SE(3) + Narrowband)
        // -----------------------------------------------------------------
        const isManip = this.scene === "manipulation";
        const topoRings = isManip ? 1 : 2;
        const restExcl = this.isShell ? 0.0 : 0.0025;
        const { vtFiltOff, vtFiltTgt, eeFiltOff, eeFiltTgt } = buildContactFilters(mesh, topoRings, restExcl);

        const offSurfVerts = 0;
        const offVtFiltOff = offSurfVerts + SV;
        const offVtFiltTgt = offVtFiltOff + vtFiltOff.length;
        const offEeFiltOff = offVtFiltTgt + vtFiltTgt.length;
        const offEeFiltTgt = offEeFiltOff + eeFiltOff.length;
        const offFaces = offEeFiltTgt + eeFiltTgt.length;
        const offEdges = offFaces + F * 3;
        const filtTotal = offEdges + E * 2;
        const filtArr = new Uint32Array(Math.max(4, filtTotal));
        filtArr.set(mesh.surfaceIds, offSurfVerts);
        filtArr.set(vtFiltOff, offVtFiltOff);
        filtArr.set(vtFiltTgt, offVtFiltTgt);
        filtArr.set(eeFiltOff, offEeFiltOff);
        filtArr.set(eeFiltTgt, offEeFiltTgt);
        filtArr.set(mesh.surfaceFacesGlobal, offFaces);
        filtArr.set(mesh.surfaceEdgesGlobal, offEdges);

        const maxOuterVt = this.maxVtPairs;
        const maxOuterEe = Math.max(131072, Math.ceil(this.maxEePairs * 0.65));
        const maxSubVt = maxOuterVt;
        const maxSubEe = maxOuterEe;

        const offUnsortedE = F * 10;
        const offSortedF = offUnsortedE + E * 10;
        const offSortedE = offSortedF + F * 20;
        const offNbF = offSortedE + E * 16;
        const offNbE = offNbF + F * 8;
        const primScratchFloats = Math.max(16, offNbE + E * 8);

        const offOuterEe = maxOuterVt * 2;
        const offGradVt = offOuterEe + maxOuterEe * 2;
        const offGradEe = offGradVt + maxSubVt * 2;
        const offDatVt = offGradEe + maxSubEe * 2;
        const offDatEe = offDatVt + maxSubVt * 2;
        const pairsTotalU32 = offDatEe + maxSubEe * 2;

        this.bpLayoutInfo = {
            V, F, E, SV,
            maxOuterVt, maxOuterEe, maxSubVt, maxSubEe,
            wgV: Math.ceil(V / 64),
            wgF: Math.ceil(F / 64),
            wgE: Math.ceil(E / 64),
            wgSV: Math.ceil(SV / 64),
            wgFE: Math.ceil(F / 64) + Math.ceil(E / 64),
            offSurfVerts, offVtFiltOff, offVtFiltTgt, offEeFiltOff, offEeFiltTgt, offFaces, offEdges,
            offUnsortedE, offSortedF, offSortedE, offNbF, offNbE,
            offOuterEe, offGradVt, offGradEe, offDatVt, offDatEe,
        };

        this.bpUniformAB = new ArrayBuffer(144);
        this.bpUniformBuf = track(makeBuf(device, 144, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, "bpUniforms"));
        this.bpContactParamsBuf = track(
            makeBuf(
                device,
                16,
                GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
                "bpContactParams",
                new Uint32Array([offFaces, offEdges, offGradVt, offGradEe])
            )
        );

        this.bpFiltBuf = track(makeBuf(device, filtArr.byteLength, RO, "bpFilt", filtArr));
        this.bpMetaBuf = track(makeBuf(device, 128 * 4, RW, "bpMeta"));
        this.bpIndirectBuf = track(
            makeBuf(device, 64 * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST, "bpIndirect")
        );
        this.bpHashBuf = track(makeBuf(device, 24578 * 4, RW, "bpHash"));
        this.bpPrimScratchBuf = track(makeBuf(device, primScratchFloats * 4, RW, "bpPrimScratch"));
        this.bpRefBuf = track(makeBuf(device, 13 * V * 4, RW, "bpRef"));
        this.bpPairsBuf = track(makeBuf(device, pairsTotalU32 * 4, RW, "bpPairs"));

        this._bpZeroMeta = new Uint32Array(128);
        this._bpZeroCounts = new Uint32Array(8192);

        const mkBG = (pipe, entries) =>
            device.createBindGroup({
                layout: pipe.getBindGroupLayout(0),
                entries: entries.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
            });
        const mkBGL = (layout, entries) =>
            device.createBindGroup({
                layout,
                entries: entries.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
            });

        // Broadphase bind groups
        this.bgBpSe3 = mkBGL(bpPipes.bglSe3, [
            [0, this.bpUniformBuf],
            [1, this.posBuf],
            [2, this.inertialBuf],
            [3, this.bodyContactBuf],
            [4, this.candidateBuf],
            [5, this.bpRefBuf],
            [6, this.bpMetaBuf],
            [7, this.cbStepAuxBuf],
        ]);
        this.bgBpSe3Ind = mkBGL(bpPipes.bglSe3Ind, [
            [0, this.bpUniformBuf],
            [1, this.bpMetaBuf],
            [2, this.bpIndirectBuf],
        ]);
        this.bgBpHash = mkBGL(bpPipes.bglHash, [
            [0, this.bpUniformBuf],
            [1, this.candidateBuf],
            [2, this.bpFiltBuf],
            [3, this.bpPrimScratchBuf],
            [4, this.bpHashBuf],
            [5, this.bpRefBuf],
            [6, this.bpMetaBuf],
        ]);
        this.bgBpQuery = mkBGL(bpPipes.bglQuery, [
            [0, this.bpUniformBuf],
            [1, this.candidateBuf],
            [2, this.bpFiltBuf],
            [3, this.bpPrimScratchBuf],
            [4, this.bpHashBuf],
            [5, this.bpPairsBuf],
            [6, this.bpMetaBuf],
        ]);
        this.bgBpNb = mkBGL(bpPipes.bglNb, [
            [0, this.bpUniformBuf],
            [1, this.posBuf],
            [2, this.candidateBuf],
            [3, this.bpFiltBuf],
            [4, this.bpRefBuf],
            [5, this.bpPrimScratchBuf],
            [6, this.bpMetaBuf],
        ]);
        this.bgBpNbInd = mkBGL(bpPipes.bglNbInd, [
            [0, this.bpUniformBuf],
            [1, this.posBuf],
            [2, this.candidateBuf],
            [3, this.bpFiltBuf],
            [4, this.bpRefBuf],
            [5, this.bpPrimScratchBuf],
            [6, this.bpMetaBuf],
            [7, this.bpIndirectBuf],
        ]);
        this.bgBpCompact = mkBGL(bpPipes.bglCompact, [
            [0, this.bpUniformBuf],
            [1, this.bpFiltBuf],
            [2, this.bpRefBuf],
            [3, this.bpPrimScratchBuf],
            [4, this.bpPairsBuf],
            [5, this.bpMetaBuf],
        ]);
        this.bgBpFin = mkBGL(bpPipes.bglFin, [
            [0, this.bpUniformBuf],
            [1, this.bpMetaBuf],
            [2, this.bpIndirectBuf],
            [3, this.scalarsBuf],
        ]);
        this.bgBpDat = mkBGL(bpPipes.bglDat, [
            [0, this.bpUniformBuf],
            [1, this.candidateBuf],
            [2, this.displacementBuf],
            [3, this.bpFiltBuf],
            [4, this.bpPairsBuf],
            [5, this.bpMetaBuf],
            [6, this.fractionsBuf],
        ]);
        this.bgBpCm = mkBGL(bpPipes.bglCm, [
            [0, this.bpUniformBuf],
            [1, this.inertialBuf],
            [2, this.candidateBuf],
            [3, this.displacementBuf],
            [4, this.fractionsBuf],
            [5, this.bpRefBuf],
            [6, this.bpMetaBuf],
        ]);

        // Fused Gradient + 3x3 Hessian + Vertex Energy bind groups (3 passes total!)
        if (!this.isShell) {
            this.bgCbTetGH = mkBG(cbPipes.pTetGradHdiag, [
                [0, this.uniformBuf],
                [1, this.cbTlParamsBuf],
                [2, this.scalarsBuf],
                [3, this.candidateBuf],
                [4, this.elementIndicesBuf],
                [5, this.inverseRestBuf],
                [6, this.elementWeightsBuf],
                [7, this.cbCornerGHBuf],
            ]);
            this.bgCbGatherVe = mkBG(cbPipes.pGatherVeTet, [
                [0, this.uniformBuf],
                [1, this.cbCornerGHBuf],
                [2, this.cbElemCsrBuf],
                [3, this.contactHeadsBuf],
                [4, this.cbContribsBuf],
                [5, this.candidateBuf],
                [6, this.cbStepAuxBuf],
                [7, this.gradBuf],
                [8, this.cbHdiagBuf],
            ]);
        } else {
            this.bgCbGatherVe = mkBG(cbPipes.pGatherVeShell, [
                [0, this.uniformBuf],
                [1, this.cornerGradBuf],
                [2, this.cbElemCsrBuf],
                [3, this.contactHeadsBuf],
                [4, this.cbContribsBuf],
                [5, this.candidateBuf],
                [6, this.cbStepAuxBuf],
                [7, this.gradBuf],
                [8, this.cbHdiagBuf],
            ]);
        }

        this.bgCbContactVTEEGH = mkBG(cbPipes.pContactVTEEGradHdiag, [
            [0, this.uniformBuf],
            [1, this.bpContactParamsBuf],
            [2, this.scalarsBuf],
            [3, this.candidateBuf],
            [4, this.posBuf],
            [5, this.bpFiltBuf],
            [6, this.bpPairsBuf],
            [7, this.bpMetaBuf],
            [8, this.contactHeadsBuf],
            [9, this.cbContribsBuf],
        ]);
        this.bgCbRmsPartial = mkBG(cbPipes.pRmsPartial, [
            [0, this.uniformBuf],
            [1, this.gradBuf],
            [2, this.rmsPartialBuf],
        ]);

        // Two-Level Additive SPD Preconditioned CB-LBFGS bind groups
        // M^{-1} = c0 * P^{-1} + c1 * S^2 * (S^2 P)^{-1} * S^2
        this.bgTlSmoothGhP1 = mkBG(cbPipes.pTlSmoothGhP1, [
            [0, this.cbTlParamsBuf], [1, this.graphRowPtrBuf], [2, this.graphSrcBuf],
            [3, this.gradBuf], [4, this.cbHdiagBuf], [5, this.cbTlBufA], [6, this.cbTlHdiagScratch],
        ]);
        this.bgTlSmoothGhP2 = mkBG(cbPipes.pTlSmoothGhP2, [
            [0, this.cbTlParamsBuf], [1, this.graphRowPtrBuf], [2, this.graphSrcBuf],
            [3, this.cbTlBufA], [4, this.cbTlHdiagScratch], [5, this.cbTlBufB], [6, this.cbHdiagBuf],
        ]);
        this.bgTlSmoothAToB = mkBG(cbPipes.pTlSmooth, [
            [0, this.cbTlParamsBuf], [1, this.graphRowPtrBuf], [2, this.graphSrcBuf], [3, this.cbTlBufA], [4, this.cbTlBufB],
        ]);
        this.bgTlSmoothPostA = mkBG(cbPipes.pTlSmoothPost, [
            [0, this.cbTlParamsBuf], [1, this.graphRowPtrBuf], [2, this.graphSrcBuf], [3, this.cbTlBufA], [4, this.displacementBuf], [5, this.fractionsBuf],
        ]);
        this.bgTlSmoothPostB = mkBG(cbPipes.pTlSmoothPost, [
            [0, this.cbTlParamsBuf], [1, this.graphRowPtrBuf], [2, this.graphSrcBuf], [3, this.cbTlBufB], [4, this.displacementBuf], [5, this.fractionsBuf],
        ]);

        this.bgTlIter0Pre = mkBG(cbPipes.pTlIter0Pre, [
            [0, this.uniformBuf],
            [1, this.cbParamsBuf],
            [2, this.cbTlParamsBuf],
            [3, this.candidateBuf],
            [4, this.gradBuf],
            [5, this.cbTlBufB],
            [6, this.cbHdiagBuf],
            [7, this.cbVecsBuf],
            [8, this.cbStateBuf],
            [9, this.cbTlBufA],
            [10, this.displacementBuf],
        ]);
        this.bgTlReduceSlots = this.cbParamsBufs.map((pBuf) =>
            mkBG(cbPipes.pTlReduce, [
                [0, this.uniformBuf],
                [1, pBuf],
                [2, this.cbTlParamsBuf],
                [3, this.candidateBuf],
                [4, this.gradBuf],
                [5, this.cbTlBufB],
                [6, this.cbHdiagBuf],
                [7, this.cbVecsBuf],
                [8, this.cbStateBuf],
                [9, this.cbPartialsBuf],
            ])
        );
        this.bgCbFinishSolve = mkBG(cbPipes.pFinishSolve, [
            [0, this.cbParamsBuf],
            [1, this.cbPartialsBuf],
            [2, this.cbStateBuf],
        ]);
        this.bgTlApplyPre = mkBG(cbPipes.pTlApplyPre, [
            [0, this.uniformBuf],
            [1, this.cbTlParamsBuf],
            [2, this.candidateBuf],
            [3, this.gradBuf],
            [4, this.cbTlBufB],
            [5, this.cbHdiagBuf],
            [6, this.cbVecsBuf],
            [7, this.cbStateBuf],
            [8, this.cbTlBufA],
            [9, this.displacementBuf],
        ]);

        this._uploadStaticH();
        this._uploadTlParams();
        this._uploadBpUniforms();
        this._resetBroadphaseState();
    }

    _uploadTlParams() {
        if (!this.cbTlParamsBuf) return;
        const ab = new ArrayBuffer(32);
        const u32 = new Uint32Array(ab);
        const f32 = new Float32Array(ab);
        u32[0] = this.mesh.vertexCount;
        f32[1] = this.tlConfig.w;
        f32[2] = this.tlConfig.c0;
        f32[3] = this.tlConfig.c1;
        f32[4] = this.maxVertDisp;
        f32[5] = this.tlConfig.volHScale;
        this.device.queue.writeBuffer(this.cbTlParamsBuf, 0, ab);
    }

    _uploadBpUniforms() {
        if (!this.bpUniformBuf || !this.bpLayoutInfo) return;
        const L = this.bpLayoutInfo;
        const u32 = new Uint32Array(this.bpUniformAB);
        const f32 = new Float32Array(this.bpUniformAB);

        const clothRadius = this.uniformF32[16];
        const baseQueryRadius = this.uniformF32[20];
        const datGamma = this.uniformF32[22];
        const edgeEps = this.uniformF32[24];
        const dt = this.uniformF32[8];
        const gravity = this.uniformF32[10];
        const gravDisp = gravity * dt * dt;

        // Generic spatial-hash invariant: since cellE = queryRadius + maxEdge, raising a tiny
        // queryRadius up to 0.28 * restMaxEdge barely affects hash cells while nearly doubling datRadius!
        const queryRadius = Math.max(baseQueryRadius, 0.28 * this.restMaxEdge);
        const datRadius = 0.5 * datGamma * queryRadius;
        this.extraPredPasses = Math.max(1, Math.min(4, Math.ceil(0.011 / Math.max(datRadius, 0.001)) - 1));

        u32[0] = L.V; u32[1] = L.F; u32[2] = L.E; u32[3] = L.SV;
        u32[4] = L.maxOuterVt; u32[5] = L.maxOuterEe; u32[6] = L.maxSubVt; u32[7] = L.maxSubEe;
        f32[8] = queryRadius; f32[9] = clothRadius; f32[10] = datGamma; f32[11] = datRadius;
        f32[12] = edgeEps; u32[13] = L.wgV; u32[14] = L.wgF; u32[15] = L.wgE;
        u32[16] = L.wgSV; u32[17] = L.wgFE; u32[18] = L.offSurfVerts; u32[19] = L.offVtFiltOff;
        u32[20] = L.offVtFiltTgt; u32[21] = L.offEeFiltOff; u32[22] = L.offEeFiltTgt; u32[23] = L.offFaces;
        u32[24] = L.offEdges; u32[25] = L.offUnsortedE; u32[26] = L.offSortedF; u32[27] = L.offSortedE;
        u32[28] = L.offNbF; u32[29] = L.offNbE; u32[30] = L.offOuterEe; u32[31] = L.offGradVt;
        u32[32] = L.offGradEe; u32[33] = L.offDatVt; u32[34] = L.offDatEe; f32[35] = gravDisp;
        this.device.queue.writeBuffer(this.bpUniformBuf, 0, this.bpUniformAB);
    }

    _resetBroadphaseState() {
        if (!this.bpMetaBuf) return;
        this._bpNeedsInit = true;
        this.device.queue.writeBuffer(this.bpMetaBuf, 0, this._bpZeroMeta);
        this.device.queue.writeBuffer(this.bpHashBuf, 0, this._bpZeroCounts);
    }

    _uploadStaticH() {
        if (!this.cbStepAuxBuf) return;
        const V = this.mesh.vertexCount;
        const rest = this.mesh.restPositions;
        const mass = this.mesh.vertexMass;

        let staticKey;
        const sh = new Float32Array(V);

        if (this.isShell && this.mesh.shell) {
            const isManip = this.scene === "manipulation";
            const mu = isManip ? 25.0 : 20.0;
            const bulk = isManip ? 65.0 : 60.0;
            staticKey = `shell:${mu}:${bulk}`;
            if (staticKey === this._cbLastStaticKey) return;
            this._cbLastStaticKey = staticKey;

            const elemIds = this.mesh.shell.indices;
            const invRest = this.mesh.shell.inverseRest;
            const weights = this.mesh.shell.weights;
            const F = this.mesh.surfaceFaceCount;
            const ETotal = elemIds.length / 4;
            const coeff = mu + 0.5 * bulk;

            for (let f = 0; f < F; f++) {
                const i0 = elemIds[4 * f];
                const i1 = elemIds[4 * f + 1];
                const i2 = elemIds[4 * f + 2];
                const d00 = invRest[4 * f];
                const d01 = invRest[4 * f + 1];
                const d10 = invRest[4 * f + 2];
                const d11 = invRest[4 * f + 3];
                const w1 = d00 * d00 + d10 * d10;
                const w2 = d01 * d01 + d11 * d11;
                const w0 = (d00 + d01) * (d00 + d01) + (d10 + d11) * (d10 + d11);
                const c = weights[f] * coeff;
                sh[i0] += c * w0;
                sh[i1] += c * w1;
                sh[i2] += c * w2;
            }
            for (let h = F; h < ETotal; h++) {
                const bw = weights[h] * 4.0;
                sh[elemIds[4 * h]] += bw;
                sh[elemIds[4 * h + 1]] += bw;
                sh[elemIds[4 * h + 2]] += bw;
                sh[elemIds[4 * h + 3]] += bw;
            }
        } else if (this.mesh.tetDmInv) {
            const mu = this.params.youngModulus / (2.0 * (1.0 + this.params.poissonRatio));
            staticKey = `tet:${mu}`;
            if (staticKey === this._cbLastStaticKey) return;
            this._cbLastStaticKey = staticKey;

            const T = this.mesh.tetCount;
            const tets = this.mesh.tets;
            const dmInv = this.mesh.tetDmInv;
            const vol = this.mesh.tetVolume;
            for (let t = 0; t < T; t++) {
                const to = t * 4;
                const i = tets[to], j = tets[to + 1], k = tets[to + 2], l = tets[to + 3];
                const mo = t * 9;
                const wj0 = dmInv[mo + 0], wj1 = dmInv[mo + 3], wj2 = dmInv[mo + 6];
                const wk0 = dmInv[mo + 1], wk1 = dmInv[mo + 4], wk2 = dmInv[mo + 7];
                const wl0 = dmInv[mo + 2], wl1 = dmInv[mo + 5], wl2 = dmInv[mo + 8];
                const wi0 = -(wj0 + wk0 + wl0);
                const wi1 = -(wj1 + wk1 + wl1);
                const wi2 = -(wj2 + wk2 + wl2);
                const vm = vol[t] * mu;
                sh[i] += vm * (wi0 * wi0 + wi1 * wi1 + wi2 * wi2);
                sh[j] += vm * (wj0 * wj0 + wj1 * wj1 + wj2 * wj2);
                sh[k] += vm * (wk0 * wk0 + wk1 * wk1 + wk2 * wk2);
                sh[l] += vm * (wl0 * wl0 + wl1 * wl1 + wl2 * wl2);
            }
        } else {
            return;
        }

        const out = this.cbRestMassHData;
        for (let v = 0; v < V; v++) {
            const o5 = v * 5;
            const o3 = v * 3;
            out[o5 + 0] = rest[o3 + 0];
            out[o5 + 1] = rest[o3 + 1];
            out[o5 + 2] = rest[o3 + 2];
            out[o5 + 3] = mass[v];
            out[o5 + 4] = sh[v];
        }
        // Upload static restMassH(5V) slice at byte offset 0 of cbStepAuxBuf
        this.device.queue.writeBuffer(this.cbStepAuxBuf, 0, out);
    }

    uploadUniforms() {
        super.uploadUniforms();
        this._uploadStaticH();
        this._uploadTlParams();
        this._uploadBpUniforms();
    }

    reset() {
        super.reset();
        this._resetBroadphaseState();
    }

    setEngine(mode) {
        if (mode !== "cblbfgs" && mode !== "nedo") {
            throw new Error(`Unknown engine mode: ${mode}`);
        }
        if (mode !== this.engine) {
            this.engine = mode;
            if (mode === "cblbfgs") {
                this._resetBroadphaseState();
            }
        }
        globalThis.__FAST_CLOTH_DEFAULT_ENGINE = mode;
    }

    // GPU-conditional outer 16^3 hash + two-level narrowband refresh (0 workgroups when clean!)
    encodeBpRefresh(pass, isInnerExpand) {
        const bp = this.bpPipes;
        const ind = this.bpIndirectBuf;

        // 1. Conditional Outer 16^3 Counting-Sort Spatial Hash
        pass.setPipeline(bp.pSetOuterIndirect);
        pass.setBindGroup(0, this.bgBpSe3Ind);
        pass.dispatchWorkgroups(1);

        pass.setBindGroup(0, this.bgBpHash);
        pass.setPipeline(bp.pHashPrep);
        pass.dispatchWorkgroupsIndirect(ind, BP_IND_HASH_PREP);
        pass.setPipeline(bp.pHashKeysHist);
        pass.dispatchWorkgroupsIndirect(ind, BP_IND_HASH_PRIM);
        pass.setPipeline(bp.pHashPrefixFused);
        pass.dispatchWorkgroupsIndirect(ind, BP_IND_PREFIX_2);
        pass.setPipeline(bp.pHashScatter);
        pass.dispatchWorkgroupsIndirect(ind, BP_IND_HASH_PRIM);

        pass.setPipeline(bp.pHashQueryVTEE);
        pass.setBindGroup(0, this.bgBpQuery);
        pass.dispatchWorkgroupsIndirect(ind, BP_IND_QUERY_VTEE);

        // 2. Fused Outer Finalize + Two-Level Narrowband Compaction
        pass.setPipeline(bp.pHashFinAndSetNb);
        pass.setBindGroup(0, this.bgBpNbInd);
        pass.dispatchWorkgroups(1);

        pass.setBindGroup(0, this.bgBpNb);
        pass.setPipeline(isInnerExpand ? bp.pNbPrepExpand : bp.pNbPrepBuild);
        pass.dispatchWorkgroupsIndirect(ind, BP_IND_NB_PREP);
        pass.setPipeline(bp.pNbBuildAabbs);
        pass.dispatchWorkgroupsIndirect(ind, BP_IND_NB_AABBS);

        pass.setPipeline(bp.pNbCompactVTEE);
        pass.setBindGroup(0, this.bgBpCompact);
        pass.dispatchWorkgroupsIndirect(ind, BP_IND_NB_VTEE);

        pass.setPipeline(bp.pNbFinalize);
        pass.setBindGroup(0, this.bgBpFin);
        pass.dispatchWorkgroups(1);
    }

    encodePrepareStep(pass) {
        if (this.engine !== "cblbfgs" || !this.bpPipes) {
            return super.encodePrepareStep(pass);
        }
        const bp = this.bpPipes;
        const np = this.pipelines;
        const ind = this.bpIndirectBuf;

        if (this.scene === "cloth") {
            const dt = this.params.timestep;
            const turn = Math.fround(sphereAngleAtTime((this.stepCount + 1) * dt) - sphereAngleAtTime(this.stepCount * dt));
            if (turn !== this.lastSphereTurn) {
                this.lastSphereTurn = turn;
                this.sphereTurnBuf[0] = turn;
                this.device.queue.writeBuffer(this.uniformBuf, 140, this.sphereTurnBuf);
            }
        }

        this.targetIterations = Math.max(1, Math.round(this.params.iterations));
        this.iterIndex = 0;

        // 1. Inertial target + body contact query (exact shared physics!)
        pass.setPipeline(np.pPrepareStep);
        pass.setBindGroup(0, this.bgPrepareStep);
        pass.dispatchWorkgroups(this.wgVerts64);

        // 2. Step prep + stepAux packing + incremental GPU SE(3) rigid recentering
        pass.setBindGroup(0, this.bgBpSe3);
        pass.setPipeline(bp.pStepPrepReset);
        pass.dispatchWorkgroups(1);
        pass.setPipeline(bp.pSe3MeansCheck);
        pass.dispatchWorkgroups(this.wgVerts64);

        pass.setBindGroup(0, this.bgBpSe3Ind);
        pass.setPipeline(bp.pSe3Decide);
        pass.dispatchWorkgroups(1);
        if (this.useSe3) {
            pass.setBindGroup(0, this.bgBpSe3);
            pass.setPipeline(bp.pSe3Cov);
            pass.dispatchWorkgroupsIndirect(ind, BP_IND_SE3_V);
            pass.setPipeline(bp.pSe3Polar);
            pass.dispatchWorkgroupsIndirect(ind, BP_IND_SE3_1);
            pass.setPipeline(bp.pSe3Bounds);
            pass.dispatchWorkgroupsIndirect(ind, BP_IND_SE3_V);
            pass.setPipeline(bp.pSe3Verify);
            pass.dispatchWorkgroupsIndirect(ind, BP_IND_SE3_V);
            pass.setPipeline(bp.pSe3Commit);
            pass.dispatchWorkgroupsIndirect(ind, BP_IND_SE3_V);
        }

        // 3. Only build pre-predictor broadphase on first step after reset/engine-swap! (-11 dispatches/step!)
        if (this._bpNeedsInit) {
            this.encodeBpRefresh(pass, false);
            this._bpNeedsInit = false;
        }

        // 4. Predictor DAT Pass 1 (pos -> inertial - g*dt^2, bounded by outerRef & subRef)
        pass.setBindGroup(0, this.bgBpCm);
        pass.setPipeline(bp.pPredInitDisp);
        pass.dispatchWorkgroups(this.wgVerts64);

        pass.setPipeline(bp.pDatTruncVTEE);
        pass.setBindGroup(0, this.bgBpDat);
        pass.dispatchWorkgroupsIndirect(ind, BP_IND_DAT_VTEE);

        pass.setBindGroup(0, this.bgBpCm);
        pass.setPipeline(bp.pCommitAndCheck);
        pass.dispatchWorkgroups(this.wgVerts64);

        // 5. Post-predictor refresh (outer/narrowband build if predictor exited)
        this.encodeBpRefresh(pass, false);

        // Extra indirect predictor passes (0 workgroups when predActive == 0)
        for (let p = 0; p < this.extraPredPasses; p++) {
            pass.setBindGroup(0, this.bgBpCm);
            pass.setPipeline(bp.pPredInitDisp);
            pass.dispatchWorkgroupsIndirect(ind, BP_IND_PRED_V);

            pass.setPipeline(bp.pDatTruncVTEE);
            pass.setBindGroup(0, this.bgBpDat);
            pass.dispatchWorkgroupsIndirect(ind, BP_IND_PRED_DAT);

            pass.setBindGroup(0, this.bgBpCm);
            pass.setPipeline(bp.pCommitAndCheck);
            pass.dispatchWorkgroupsIndirect(ind, BP_IND_PRED_V);

            this.encodeBpRefresh(pass, false);
        }

        // 6. Initial gradient + 3x3 Hessian at post-predictor candidate
        this.encodeGradient(pass);
        this.phase = "iterating";
    }

    encodeDetect(pass, which, isPred = false) {
        if (this.engine === "cblbfgs" && this.bpPipes) {
            this.encodeBpRefresh(pass, true);
        } else {
            super.encodeDetect(pass, which, isPred);
        }
    }

    encodeGradient(pass) {
        if (this.engine === "cblbfgs" && this.cbPipes) {
            const cb = this.cbPipes;
            const ind = this.bpIndirectBuf;
            if (this.isShell) {
                pass.setPipeline(this.pipelines.pElasticity);
                pass.setBindGroup(0, this.bgElasticity);
                pass.dispatchWorkgroups(this.wgElastic64);
            } else {
                pass.setPipeline(cb.pTetGradHdiag);
                pass.setBindGroup(0, this.bgCbTetGH);
                pass.dispatchWorkgroups(this.wgTets64);
            }

            // Single fused narrowband VT + undirected EE contact grad + 3x3 Hessian!
            pass.setPipeline(cb.pContactVTEEGradHdiag);
            pass.setBindGroup(0, this.bgCbContactVTEEGH);
            pass.dispatchWorkgroupsIndirect(ind, BP_IND_GRAD_VTEE);

            // Single fused Gather + Contact List + Vertex Energy + Body Contact + StaticH! (-1 dispatch/iter!)
            pass.setPipeline(this.isShell ? cb.pGatherVeShell : cb.pGatherVeTet);
            pass.setBindGroup(0, this.bgCbGatherVe);
            pass.dispatchWorkgroups(this.wgVerts32);
        } else {
            super.encodeGradient(pass);
        }
    }

    encodeGradientRms(pass) {
        if (this.engine === "cblbfgs" && this.cbPipes) {
            pass.setPipeline(this.cbPipes.pRmsPartial);
            pass.setBindGroup(0, this.bgCbRmsPartial);
            pass.dispatchWorkgroups(this.wgVerts64);
        }
        super.encodeGradientRms(pass);
    }

    encodeOneCblbfgsIteration(pass) {
        const cb = this.cbPipes;
        const bp = this.bpPipes;
        const ind = this.bpIndirectBuf;
        const pSteps = this.tlConfig.p;

        // 1. Compute (gTil, hdiagTil) = (S^2 g, S^2 P) into (cbTlBufB, cbHdiagBuf[6V..12V])
        pass.setPipeline(cb.pTlSmoothGhP1);
        pass.setBindGroup(0, this.bgTlSmoothGhP1);
        pass.dispatchWorkgroups(this.wgVerts64);
        pass.setPipeline(cb.pTlSmoothGhP2);
        pass.setBindGroup(0, this.bgTlSmoothGhP2);
        pass.dispatchWorkgroups(this.wgVerts64);

        // 2. Two-Level SPD Preconditioned Compact L-BFGS (M = 6) -> zOut in cbTlBufA, local+hist in disp
        if (this.iterIndex === 0) {
            pass.setPipeline(cb.pTlIter0Pre);
            pass.setBindGroup(0, this.bgTlIter0Pre);
            pass.dispatchWorkgroups(this.wgVerts64);
        } else {
            const maxSlots = Math.min(this.iterIndex - 1, 6);
            pass.setPipeline(cb.pTlReduce);
            pass.setBindGroup(0, this.bgTlReduceSlots[maxSlots]);
            pass.dispatchWorkgroups(this.wgVerts64);

            pass.setPipeline(cb.pFinishSolve);
            pass.setBindGroup(0, this.bgCbFinishSolve);
            pass.dispatchWorkgroups(1);

            pass.setPipeline(cb.pTlApplyPre);
            pass.setBindGroup(0, this.bgTlApplyPre);
            pass.dispatchWorkgroups(this.wgVerts64);
        }

        // 3. Apply S^p to zOut + fuse final smooth with combine + maxVertDisp + frac=1!
        if (pSteps >= 2) {
            pass.setPipeline(cb.pTlSmooth);
            pass.setBindGroup(0, this.bgTlSmoothAToB);
            pass.dispatchWorkgroups(this.wgVerts64);

            pass.setPipeline(cb.pTlSmoothPost);
            pass.setBindGroup(0, this.bgTlSmoothPostB);
            pass.dispatchWorkgroups(this.wgVerts64);
        } else {
            pass.setPipeline(cb.pTlSmoothPost);
            pass.setBindGroup(0, this.bgTlSmoothPostA);
            pass.dispatchWorkgroups(this.wgVerts64);
        }

        // 4. Single fused narrowband VT + undirected EE DAT truncation & two-level commit!
        pass.setPipeline(bp.pDatTruncVTEE);
        pass.setBindGroup(0, this.bgBpDat);
        pass.dispatchWorkgroupsIndirect(ind, BP_IND_DAT_VTEE);

        pass.setPipeline(bp.pCommitAndCheck);
        pass.setBindGroup(0, this.bgBpCm);
        pass.dispatchWorkgroups(this.wgVerts64);
    }

    encodeOneNeDOIteration(pass) {
        if (this.engine === "cblbfgs" && this.cbPipes) {
            this.encodeOneCblbfgsIteration(pass);
        } else {
            super.encodeOneNeDOIteration(pass);
        }
    }

    // Apples-to-apples pure GPU compute benchmark for either engine ("cblbfgs" | "nedo")
    async benchmarkEngine(mode, nSteps = 300, warmup = 10, iters = this.params.iterations, batchSize = 10) {
        const prevEngine = this.engine;
        const prevIters = this.params.iterations;
        this.setEngine(mode);
        this.params.iterations = iters;
        this.uploadUniforms();

        // Warmup
        this.reset();
        let done = 0;
        while (done < warmup) {
            const b = Math.min(batchSize, warmup - done);
            done += this.advanceSteps(b * iters, b, false).stepsCompleted;
        }
        await this.device.queue.onSubmittedWorkDone();

        // Timed run (properly counts stepsCompleted even when needsPerStepUniform splits batches!)
        this.reset();
        await this.device.queue.onSubmittedWorkDone();
        const t0 = performance.now();
        done = 0;
        while (done < nSteps) {
            const b = Math.min(batchSize, nSteps - done);
            const lastBatch = done + b >= nSteps;
            done += this.advanceSteps(b * iters, b, lastBatch).stepsCompleted;
        }
        await this.device.queue.onSubmittedWorkDone();
        const elapsedMs = performance.now() - t0;

        while (this.readbackPending) {
            await new Promise((r) => setTimeout(r, 1));
        }

        const diag = { ...this.latestDiag };
        const msPerSub = elapsedMs / nSteps;
        const renderFps = (nSteps / 10.0) / (elapsedMs / 1000.0);

        this.setEngine(prevEngine);
        this.params.iterations = prevIters;
        this.uploadUniforms();

        return {
            engine: mode,
            iters,
            steps: nSteps,
            elapsedMs,
            msPerSub,
            renderFps,
            gradRms: diag.gradRms,
            invertedTets: diag.invertedTets,
            lowestY: diag.lowestY,
            maxSpeed: diag.maxSpeed,
            vtPairs: diag.vtPairs,
            eePairs: diag.eePairs,
            detections: diag.detections,
            vtOverflow: diag.vtOverflow,
            eeOverflow: diag.eeOverflow,
        };
    }
}

export { DEFAULT_SIM_PARAMS, DualEngineSolver as NedoSolver };
