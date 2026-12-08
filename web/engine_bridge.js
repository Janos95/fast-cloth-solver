// =========================================================================
// DualEngineSolver: swaps cleanly between our full CUDA-architecture pure-WGSL
// solver (Two-Level Additive SPD Preconditioned L-BFGS M=6 + 16^3 spatial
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

// Selects either the portable fallback or subgroup variant blocks inside a .wgsl file.
// Subgroup variants are wrapped in /* ... */ inside the .wgsl source so the file remains
// valid standalone WGSL without preprocessing when the subgroups feature is unavailable.
function selectSubgroupWgsl(wgsl, useSubgroups) {
    if (!useSubgroups) return wgsl;
    return wgsl
        .replace("// @SUBGROUP_ENABLE", "enable subgroups;")
        .replace(
            /\/\/ @SUBGROUP_FALLBACK_START[\s\S]*?\/\/ @SUBGROUP_VARIANT_START\s*\/\*([\s\S]*?)\*\/\s*\/\/ @SUBGROUP_END/g,
            (_, variant) => variant.trim()
        );
}

async function getCblbfgsPipelines(device) {
    let cached = cblbfgsPipelineCache.get(device);
    if (!cached) {
        cached = (async () => {
            if (!cachedCbWgsl) cachedCbWgsl = await loadWgslText("./shaders/cblbfgs.wgsl");
            const code = selectSubgroupWgsl(cachedCbWgsl, device.features.has("subgroups"));
            const mod = await compileModule(device, "cblbfgs_wgsl", code);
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
                pTlSmooth2Post,
                pTlIter0Fused,
                pTlSmooth2Reduce,
                pTlApplyPre,
                pDampVelocity,
                pFinishStep,
                pMeasureStep,
                pUnpermutePos,
                pPermuteIn,
                pPermuteOut,
            ] = await Promise.all([
                mk("cb_tet_grad_hdiag"),
                mk("cb_contact_vtee_grad_hdiag"),
                mk("cb_gather_ve_tet"),
                mk("cb_gather_ve_shell"),
                mk("cb_rms_partial"),
                mk("cblbfgs_finish_solve"),
                mk("cb_tl_smooth2_post"),
                mk("cb_tl_iter0_fused"),
                mk("cb_tl_smooth2_reduce"),
                mk("cb_tl_apply_pre"),
                mk("cb_damp_velocity"),
                mk("cb_finish_step"),
                mk("cb_measure_step"),
                mk("cb_unpermute_pos"),
                mk("cb_permute_in"),
                mk("cb_permute_out"),
            ]);
            return {
                pTetGradHdiag,
                pContactVTEEGradHdiag,
                pGatherVeTet,
                pGatherVeShell,
                pRmsPartial,
                pFinishSolve,
                pTlSmooth2Post,
                pTlIter0Fused,
                pTlSmooth2Reduce,
                pTlApplyPre,
                pDampVelocity,
                pFinishStep,
                pMeasureStep,
                pUnpermutePos,
                pPermuteIn,
                pPermuteOut,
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
            const bpCode = selectSubgroupWgsl(cachedBpWgsl, device.features.has("subgroups"));
            const mod = await compileModule(device, "broadphase_wgsl", bpCode);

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

            const bglPrep = mkBGL("bp_bgl_prep", [U, RO, RO, RW, RW, RW, RW, RW, RW, U]);
            const bglSe3 = mkBGL("bp_bgl_se3", [U, RO, RO, RW, RW]);
            const bglSe3Ind = mkBGL("bp_bgl_se3_ind", [U, RW, RW]);
            const bglHash = mkBGL("bp_bgl_hash", [U, RO, RO, RW, RW, RW, RW, RO]);
            const bglPrefix = mkBGL("bp_bgl_prefix", [RW]);
            const bglQuery = mkBGL("bp_bgl_query", [U, RO, RO, RO, RO, RW, RW, RO]);
            const bglNb = mkBGL("bp_bgl_nb", [U, RO, RO, RO, RW, RW, RW, RO]);
            const bglCompact = mkBGL("bp_bgl_compact", [U, RO, RO, RO, RW, RW]);
            const bglFin = mkBGL("bp_bgl_fin", [U, RW, RW, RW]);
            const bglDat = mkBGL("bp_bgl_dat", [U, RO, RO, RO, RO, RW]);
            const bglCm = mkBGL("bp_bgl_cm", [U, RW, RO, RW, RO, RW]);
            const bglPredInit = mkBGL("bp_bgl_pred_init", [U, RO, RO, RW, RW]);
            const bglCf = mkBGL("bp_bgl_cf", [U, RW, RW, RO, RW, RO, RO, RO]);

            const plPrep = mkPL("bp_pl_prep", bglPrep);
            const plSe3 = mkPL("bp_pl_se3", bglSe3);
            const plSe3Ind = mkPL("bp_pl_se3_ind", bglSe3Ind);
            const plHash = mkPL("bp_pl_hash", bglHash);
            const plPrefix = mkPL("bp_pl_prefix", bglPrefix);
            const plQuery = mkPL("bp_pl_query", bglQuery);
            const plNb = mkPL("bp_pl_nb", bglNb);
            const plCompact = mkPL("bp_pl_compact", bglCompact);
            const plFin = mkPL("bp_pl_fin", bglFin);
            const plDat = mkPL("bp_pl_dat", bglDat);
            const plCm = mkPL("bp_pl_cm", bglCm);
            const plPredInit = mkPL("bp_pl_pred_init", bglPredInit);
            const plCf = mkPL("bp_pl_cf", bglCf);

            const mk = (ep, layout) =>
                device.createComputePipelineAsync({
                    label: ep,
                    layout,
                    compute: { module: mod, entryPoint: ep },
                });

            const [
                pPrepareStep,
                pSe3MeansCheck,
                pSe3Decide,
                pSe3Cov,
                pSe3Polar,
                pSe3Bounds,
                pSe3Verify,
                pSe3Commit,
                pSetOuterIndirect,
                pHashPrepBuild,
                pHashPrepExpand,
                pHashKeysHist,
                pHashPrefixFused,
                pHashScatter,
                pHashQueryVTEE,
                pNbPrepBuild,
                pNbPrepExpand,
                pNbBuildAabbs,
                pNbCompactVTEE,
                pNbFinalize,
                pDatTruncVTEE,
                pCommitAndCheck,
                pPredInitDisp,
                pCommitAndFinish,
            ] = await Promise.all([
                mk("bp_prepare_step", plPrep),
                mk("bp_se3_means_check", plSe3),
                mk("bp_se3_decide", plSe3Ind),
                mk("bp_se3_cov", plSe3),
                mk("bp_se3_polar", plSe3),
                mk("bp_se3_bounds", plSe3),
                mk("bp_se3_verify", plSe3),
                mk("bp_se3_commit", plSe3),
                mk("bp_set_outer_indirect", plSe3Ind),
                mk("bp_hash_prep_build", plHash),
                mk("bp_hash_prep_expand", plHash),
                mk("bp_hash_keys_hist", plHash),
                mk("bp_hash_prefix_fused", plPrefix),
                mk("bp_hash_scatter", plHash),
                mk("bp_hash_query_vtee", plQuery),
                mk("bp_nb_prep_build", plNb),
                mk("bp_nb_prep_expand", plNb),
                mk("bp_nb_build_aabbs", plNb),
                mk("bp_nb_compact_vtee", plCompact),
                mk("bp_nb_finalize", plFin),
                mk("bp_dat_trunc_vtee", plDat),
                mk("bp_commit_and_check", plCm),
                mk("bp_pred_init_disp", plPredInit),
                mk("bp_commit_and_finish", plCf),
            ]);

            return {
                bglPrep, bglSe3, bglSe3Ind, bglHash, bglPrefix, bglQuery, bglNb, bglCompact, bglFin, bglDat, bglCm, bglPredInit, bglCf,
                pPrepareStep, pSe3MeansCheck, pSe3Decide, pSe3Cov, pSe3Polar,
                pSe3Bounds, pSe3Verify, pSe3Commit, pSetOuterIndirect,
                pHashPrepBuild, pHashPrepExpand, pHashKeysHist, pHashPrefixFused, pHashScatter, pHashQueryVTEE,
                pNbPrepBuild, pNbPrepExpand, pNbBuildAabbs,
                pNbCompactVTEE, pNbFinalize, pDatTruncVTEE, pCommitAndCheck, pPredInitDisp, pCommitAndFinish,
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

function expandBits10(v) {
    v = (v & 0x3ff) >>> 0;
    v = (v | (v << 16)) & 0x030000ff;
    v = (v | (v << 8)) & 0x0300f00f;
    v = (v | (v << 4)) & 0x030c30c3;
    v = (v | (v << 2)) & 0x09249249;
    return v >>> 0;
}

function morton3D(x, y, z, minX, minY, minZ, invX, invY, invZ) {
    const ix = Math.min(1023, Math.max(0, Math.floor((x - minX) * invX * 1023.0)));
    const iy = Math.min(1023, Math.max(0, Math.floor((y - minY) * invY * 1023.0)));
    const iz = Math.min(1023, Math.max(0, Math.floor((z - minZ) * invZ * 1023.0)));
    return (expandBits10(ix) | (expandBits10(iy) << 1) | (expandBits10(iz) << 2)) >>> 0;
}

// Compute internal 3D Morton Z-order permutation for vertices, faces, edges, and tets.
// Preserves per-sheet contiguous vertex ranges on 3-sheet cloth scenes so grab sameSheet stays exact!
function buildMortonMesh(mesh) {
    const V = mesh.vertexCount;
    const F = mesh.surfaceFaceCount;
    const E = mesh.surfaceEdgeCount;
    const T = mesh.tetCount;
    const rest = mesh.restPositions;

    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let v = 0; v < V; v++) {
        const x = rest[3 * v], y = rest[3 * v + 1], z = rest[3 * v + 2];
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (y < minY) minY = y; if (y > maxY) maxY = y;
        if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    }
    const invX = 1.0 / Math.max(maxX - minX, 1e-6);
    const invY = 1.0 / Math.max(maxY - minY, 1e-6);
    const invZ = 1.0 / Math.max(maxZ - minZ, 1e-6);

    const isClothSheets = mesh.scene === "cloth" && V >= 3;
    const sheetSize = Math.max(1, Math.floor(V / 3));
    const vKeys = new Uint32Array(V);
    const order = new Uint32Array(V);
    for (let v = 0; v < V; v++) {
        order[v] = v;
        vKeys[v] = morton3D(rest[3 * v], rest[3 * v + 1], rest[3 * v + 2], minX, minY, minZ, invX, invY, invZ);
    }
    order.sort((a, b) => {
        if (isClothSheets) {
            const sa = Math.floor(a / sheetSize), sb = Math.floor(b / sheetSize);
            if (sa !== sb) return sa - sb;
        }
        return vKeys[a] - vKeys[b] || a - b;
    });

    const perm = order; // perm[newIdx] = origIdx
    const invPerm = new Uint32Array(V);
    for (let i = 0; i < V; i++) invPerm[perm[i]] = i;

    const restPositions = new Float32Array(V * 3);
    const vertexMass = new Float32Array(V);
    for (let i = 0; i < V; i++) {
        const o = perm[i];
        restPositions[3 * i + 0] = rest[3 * o + 0];
        restPositions[3 * i + 1] = rest[3 * o + 1];
        restPositions[3 * i + 2] = rest[3 * o + 2];
        vertexMass[i] = mesh.vertexMass[o];
    }

    // Remap 1-ring graph CSR to Morton vertex order (neighbors sorted ascending for cache locality)
    const graphRowPtr = new Uint32Array(V + 1);
    const graphSrc = new Uint32Array(mesh.graphSrc.length);
    let gCur = 0;
    for (let i = 0; i < V; i++) {
        graphRowPtr[i] = gCur;
        const o = perm[i];
        const b = mesh.graphRowPtr[o], e = mesh.graphRowPtr[o + 1];
        const start = gCur;
        for (let k = b; k < e; k++) graphSrc[gCur++] = invPerm[mesh.graphSrc[k]];
        graphSrc.subarray(start, gCur).sort();
    }
    graphRowPtr[V] = gCur;

    // Remap & sort surfaceIds ascending (Morton order -> spatially coherent VT queries!)
    const surfaceIds = new Uint32Array(mesh.surfaceIds.length);
    for (let i = 0; i < surfaceIds.length; i++) surfaceIds[i] = invPerm[mesh.surfaceIds[i]];
    surfaceIds.sort();

    // Remap & Morton-sort surface faces by centroid
    const fKeys = new Uint32Array(F);
    const fOrd = new Uint32Array(F);
    for (let f = 0; f < F; f++) {
        fOrd[f] = f;
        const a = mesh.surfaceFacesGlobal[3 * f] * 3;
        const b = mesh.surfaceFacesGlobal[3 * f + 1] * 3;
        const c = mesh.surfaceFacesGlobal[3 * f + 2] * 3;
        fKeys[f] = morton3D(
            (rest[a] + rest[b] + rest[c]) / 3,
            (rest[a + 1] + rest[b + 1] + rest[c + 1]) / 3,
            (rest[a + 2] + rest[b + 2] + rest[c + 2]) / 3,
            minX, minY, minZ, invX, invY, invZ
        );
    }
    fOrd.sort((a, b) => fKeys[a] - fKeys[b] || a - b);
    const surfaceFacesGlobal = new Uint32Array(F * 3);
    for (let f = 0; f < F; f++) {
        const of = fOrd[f];
        surfaceFacesGlobal[3 * f + 0] = invPerm[mesh.surfaceFacesGlobal[3 * of + 0]];
        surfaceFacesGlobal[3 * f + 1] = invPerm[mesh.surfaceFacesGlobal[3 * of + 1]];
        surfaceFacesGlobal[3 * f + 2] = invPerm[mesh.surfaceFacesGlobal[3 * of + 2]];
    }

    // Remap & Morton-sort surface edges by midpoint (spatially coherent EE queries!)
    const eKeys = new Uint32Array(E);
    const eOrd = new Uint32Array(E);
    for (let e = 0; e < E; e++) {
        eOrd[e] = e;
        const a = mesh.surfaceEdgesGlobal[2 * e] * 3;
        const b = mesh.surfaceEdgesGlobal[2 * e + 1] * 3;
        eKeys[e] = morton3D(
            0.5 * (rest[a] + rest[b]),
            0.5 * (rest[a + 1] + rest[b + 1]),
            0.5 * (rest[a + 2] + rest[b + 2]),
            minX, minY, minZ, invX, invY, invZ
        );
    }
    eOrd.sort((a, b) => eKeys[a] - eKeys[b] || a - b);
    const surfaceEdgesGlobal = new Uint32Array(E * 2);
    for (let e = 0; e < E; e++) {
        const oe = eOrd[e];
        surfaceEdgesGlobal[2 * e + 0] = invPerm[mesh.surfaceEdgesGlobal[2 * oe + 0]];
        surfaceEdgesGlobal[2 * e + 1] = invPerm[mesh.surfaceEdgesGlobal[2 * oe + 1]];
    }

    const out = {
        scene: mesh.scene,
        vertexCount: V,
        tetCount: T,
        surfaceVertexCount: mesh.surfaceVertexCount,
        surfaceFaceCount: F,
        surfaceEdgeCount: E,
        perm,
        invPerm,
        restPositions,
        vertexMass,
        graphRowPtr,
        graphSrc,
        surfaceIds,
        surfaceFacesGlobal,
        surfaceEdgesGlobal,
    };

    if ("shell" in mesh && mesh.shell) {
        const origIdx = mesh.shell.indices;
        const indices = new Uint32Array(origIdx.length);
        for (let k = 0; k < origIdx.length; k++) indices[k] = invPerm[origIdx[k]];
        out.shell = {
            indices,
            inverseRest: mesh.shell.inverseRest,
            weights: mesh.shell.weights,
        };
    } else if (T > 0) {
        const tKeys = new Uint32Array(T);
        const tOrd = new Uint32Array(T);
        for (let t = 0; t < T; t++) {
            tOrd[t] = t;
            const a = mesh.tets[4 * t] * 3, b = mesh.tets[4 * t + 1] * 3;
            const c = mesh.tets[4 * t + 2] * 3, d = mesh.tets[4 * t + 3] * 3;
            tKeys[t] = morton3D(
                0.25 * (rest[a] + rest[b] + rest[c] + rest[d]),
                0.25 * (rest[a + 1] + rest[b + 1] + rest[c + 1] + rest[d + 1]),
                0.25 * (rest[a + 2] + rest[b + 2] + rest[c + 2] + rest[d + 2]),
                minX, minY, minZ, invX, invY, invZ
            );
        }
        tOrd.sort((a, b) => tKeys[a] - tKeys[b] || a - b);
        const tets = new Uint32Array(T * 4);
        const tetDmInv = new Float32Array(T * 9);
        const tetVolume = new Float32Array(T);
        const counts = new Uint32Array(V);
        for (let t = 0; t < T; t++) {
            const ot = tOrd[t];
            for (let c = 0; c < 4; c++) {
                const nv = invPerm[mesh.tets[4 * ot + c]];
                tets[4 * t + c] = nv;
                counts[nv]++;
            }
            for (let k = 0; k < 9; k++) tetDmInv[9 * t + k] = mesh.tetDmInv[9 * ot + k];
            tetVolume[t] = mesh.tetVolume[ot];
        }
        const vTetRowPtr = new Uint32Array(V + 1);
        for (let v = 0; v < V; v++) vTetRowPtr[v + 1] = vTetRowPtr[v] + counts[v];
        const curs = new Uint32Array(vTetRowPtr.subarray(0, V));
        const vTetCorner = new Uint32Array(vTetRowPtr[V]);
        for (let t = 0; t < T; t++) {
            for (let c = 0; c < 4; c++) {
                const nv = tets[4 * t + c];
                vTetCorner[curs[nv]++] = 4 * t + c;
            }
        }
        out.tets = tets;
        out.tetDmInv = tetDmInv;
        out.tetVolume = tetVolume;
        out.vTetRowPtr = vTetRowPtr;
        out.vTetCorner = vTetCorner;
    }
    return out;
}

function buildSmoothPowCsr(V, rowPtr, src, w, p) {
    if (!Number.isInteger(p) || p < 0) {
        throw new Error(`buildSmoothPowCsr: p must be a non-negative integer, got ${p}`);
    }
    // Build static symmetric smoother S: (S v)_i = v_i + sum_{j!=i} (w / max(di, dj)) (v_j - v_i)
    const rowsS = new Array(V);
    for (let i = 0; i < V; i++) {
        const m = new Map();
        const beg = rowPtr[i], end = rowPtr[i + 1];
        const di = end - beg;
        let diag = 1.0;
        if (w > 0 && p > 0) {
            for (let k = beg; k < end; k++) {
                const j = src[k];
                if (j === i) continue;
                const dj = rowPtr[j + 1] - rowPtr[j];
                const cij = w / Math.max(di, dj);
                m.set(j, (m.get(j) || 0) + cij);
                diag -= cij;
            }
        }
        m.set(i, diag);
        rowsS[i] = m;
    }

    let rowsOut = rowsS;
    if (p >= 2 && w > 0) {
        for (let pow = 1; pow < p; pow++) {
            const next = new Array(V);
            for (let i = 0; i < V; i++) {
                const acc = new Map();
                for (const [k, wik] of rowsOut[i]) {
                    for (const [j, wkj] of rowsS[k]) {
                        acc.set(j, (acc.get(j) || 0) + wik * wkj);
                    }
                }
                next[i] = acc;
            }
            rowsOut = next;
        }
    }

    let nnz = 0;
    for (let i = 0; i < V; i++) nnz += rowsOut[i].size;
    // Packed 4B/nnz: col:u16 | (round(weight * 65535):u16 << 16) — halves S^p CSR traffic (487 KB -> 244 KB)!
    const out = new Uint32Array(V + 1 + nnz);
    let cur = 0;
    for (let i = 0; i < V; i++) {
        out[i] = cur;
        const entries = Array.from(rowsOut[i].entries()).sort((a, b) => a[0] - b[0]);
        for (let e = 0; e < entries.length; e++) {
            const wU16 = Math.min(65535, Math.max(0, Math.round(entries[e][1] * 65535)));
            out[(V + 1) + cur] = (entries[e][0] & 0xffff) | (wU16 << 16);
            cur++;
        }
    }
    out[V] = cur;
    return out;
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
        // Rigid SE(3) recentering helps rigid-ish volumetric bodies (ball), whereas cloth shells
        // deform/fold locally so SE(3) rejects; rejection latch in WGSL also bounds retries on tets.
        this.useSe3 = !this.isShell;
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
        if (V > 65535 || F > 65535 || E > 65535) {
            throw new Error(`DualEngineSolver requires V, F, E <= 65535 for u16 pair packing (got V=${V}, F=${F}, E=${E})`);
        }
        const RW = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
        const RO = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
        const track = (b) => (this.allBuffers.push(b), b);

        this.cbReduceWgs = Math.ceil(V / 64);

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

        // Single LbfgsParams uniform buffer (cb_tl_smooth2_reduce bounds history directly by state cnt <= 6)
        // Generic step-size safety: gammaMax = 4.0 on shells (prevents resting spikes), 12.0 on tets
        this.cbGammaMax = this.isShell ? 4.0 : 12.0;
        this._bakedMaxIter = -1;
        this.cbParamsBuf = track(
            makeBuf(device, 32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, "cbParams")
        );
        this._uploadCbParams();

        this.cbTlParamsBuf = track(makeBuf(device, 32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, "cbTlParams"));
        this.cbStateBuf = track(makeBuf(device, 128 * 4, RW, "cbState"));
        // 7 interleaved 9-float (36B) per-vertex blocks: block 0 = [xprev, gprev, gTilPrev]; blocks 1..6 = [s, y, yTil]
        this.cbVecsBuf = track(makeBuf(device, 7 * V * 36, RW, "cbVecs"));
        this.cbTlBufA = track(makeBuf(device, V * 12, RW, "cbTlBufA"));
        this.cbPartialsBuf = track(makeBuf(device, this.cbReduceWgs * 64 * 4, RW, "cbPartials"));
        // Interleaved [grad(3), P(6)] = 36B/vert (single cache line in S^p loops!)
        this.cbGradPBuf = track(makeBuf(device, V * 36, RW, "cbGradP"));
        // Interleaved [gTil(3), 0, P^{-1}(6), (S^p P)^{-1}(6)] = 64B/vert (single cache line in apply_pre!)
        this.cbInvGTilBuf = track(makeBuf(device, V * 64, RW, "cbInvGTil"));
        this.cbCornerGHBuf = track(makeBuf(device, Math.max(1, T) * 96, RW, "cbCornerGH"));
        this.cbContribsBuf = track(makeBuf(device, MAX_CONTRIBS * 32, GPUBufferUsage.STORAGE, "cbContribs"));

        // Internal 3D Morton Z-order reordering for vertices, faces, edges, and tets
        // (keeps external posBuf / readPositions() / renderer / nedo engine in original order!)
        const mMesh = buildMortonMesh(mesh);
        this.mMesh = mMesh;
        this.perm = mMesh.perm;
        this.invPerm = mMesh.invPerm;
        this.mRestPositions = mMesh.restPositions;
        this._cbZeroVel = new Float32Array(V * 3);
        this._grabVertBuf = new Uint32Array(1);
        this.cbPermBuf = track(makeBuf(device, mMesh.perm.byteLength, RO, "cbPerm", mMesh.perm));
        this.cbPosBuf = track(makeBuf(device, V * 12, RW, "cbPos", mMesh.restPositions));
        this.cbVelBuf = track(makeBuf(device, V * 12, RW, "cbVel"));
        device.queue.writeBuffer(this.candidateBuf, 0, mMesh.restPositions);
        const graphCsrArr = new Uint32Array(mMesh.graphRowPtr.length + mMesh.graphSrc.length);
        graphCsrArr.set(mMesh.graphRowPtr, 0);
        graphCsrArr.set(mMesh.graphSrc, mMesh.graphRowPtr.length);
        this.cbGraphCsrBuf = track(makeBuf(device, graphCsrArr.byteLength, RO, "cbGraphCsr", graphCsrArr));

        this._bakedTlW = this.tlConfig.w;
        this._bakedTlP = this.tlConfig.p;
        const s2CsrArr = buildSmoothPowCsr(V, mMesh.graphRowPtr, mMesh.graphSrc, this._bakedTlW, this._bakedTlP);
        this.cbS2CsrBuf = track(makeBuf(device, s2CsrArr.byteLength, RO, "cbS2Csr", s2CsrArr));

        // Fused per-vertex incident shell elasticity buffer (eliminates pElasticity dispatch + 704 KB cornerGradBuf!)
        // Layout (u32/f32):
        //   header[4] = [f32(hingeWScale), totalTriInc, totalH0Inc, totalH1Inc]
        //   triPtr(V+1), h0Ptr(V+1), h1Ptr(V+1),
        //   tris(totalTriInc * 5): [v1|(v2<<16), weight, d00, d10, d11] (QR-rotated so d01==0!)
        //   h0(totalH0Inc * 2):    [vA|(vB<<16), vC|(wU16<<16)] (wing hinges, role 0)
        //   h1(totalH1Inc * 2):    [vA|(vB<<16), vC|(wU16<<16)] (edge hinges, role 1)
        if (this.isShell && mMesh.shell) {
            const elemIds = mMesh.shell.indices;
            const invRest = mMesh.shell.inverseRest;
            const weights = mMesh.shell.weights;
            const ETotal = elemIds.length / 4;
            const H = ETotal - F;
            const vTris = Array.from({ length: V }, () => []);
            const vH0 = Array.from({ length: V }, () => []);
            const vH1 = Array.from({ length: V }, () => []);
            const pushTriQR = (vi, v1, v2, w, d00, d01, d10, d11) => {
                // Rotate 2D material frame by proper orthogonal Q (det=+1) so d01' == 0!
                const r = Math.hypot(d01, d11);
                let q00 = d00, q10 = d10, q11 = d11;
                if (r > 1e-20) {
                    const cs = d11 / r, sn = -d01 / r;
                    q00 = cs * d00 + sn * d10;
                    q10 = -sn * d00 + cs * d10;
                    q11 = r;
                }
                vTris[vi].push([v1, v2, w, q00, q10, q11]);
            };
            for (let f = 0; f < F; f++) {
                const i0 = elemIds[4 * f], i1 = elemIds[4 * f + 1], i2 = elemIds[4 * f + 2];
                const w = weights[f];
                const d00 = invRest[4 * f + 0], d01 = invRest[4 * f + 1];
                const d10 = invRest[4 * f + 2], d11 = invRest[4 * f + 3];
                // Pre-rotate each corner so vertex i is always corner 0, then QR-zero d01!
                pushTriQR(i0, i1, i2, w, d00, d01, d10, d11);
                pushTriQR(i1, i2, i0, w, d01, -(d00 + d01), d11, -(d10 + d11));
                pushTriQR(i2, i0, i1, w, -(d00 + d01), d00, -(d10 + d11), d10);
            }
            let maxHw = 0;
            for (let h = 0; h < H; h++) {
                const w = weights[F + h];
                if (w > maxHw) maxHw = w;
            }
            const hingeWScale = maxHw > 0 ? maxHw / 65535.0 : 0.0;
            const invHingeWScale = maxHw > 0 ? 65535.0 / maxHw : 0.0;
            for (let h = 0; h < H; h++) {
                const e = F + h;
                const i0 = elemIds[4 * e], i1 = elemIds[4 * e + 1], i2 = elemIds[4 * e + 2], i3 = elemIds[4 * e + 3];
                const wU16 = Math.min(65535, Math.max(0, Math.round(weights[e] * invHingeWScale)));
                // Hinge energy is invariant under (x0<->x1, x2<->x3), so only 2 roles:
                // h0 (wing): i is x0 -> (x1, x2, x3)
                // h1 (edge): i is x2 -> (x0, x1, x3)
                vH0[i0].push([i1, i2, i3, wU16]);
                vH0[i1].push([i0, i3, i2, wU16]);
                vH1[i2].push([i0, i1, i3, wU16]);
                vH1[i3].push([i1, i0, i2, wU16]);
            }
            let nTriInc = 0, nH0Inc = 0, nH1Inc = 0;
            for (let v = 0; v < V; v++) {
                nTriInc += vTris[v].length;
                nH0Inc += vH0[v].length;
                nH1Inc += vH1[v].length;
            }
            const offTriPtr = 4;
            const offH0Ptr = offTriPtr + (V + 1);
            const offH1Ptr = offH0Ptr + (V + 1);
            const offTris = offH1Ptr + (V + 1);
            const offH0 = offTris + nTriInc * 5;
            const offH1 = offH0 + nH0Inc * 2;
            const totalU32 = offH1 + nH1Inc * 2;
            const incArr = new Uint32Array(Math.max(4, totalU32));
            const incF32 = new Float32Array(incArr.buffer);
            incF32[0] = hingeWScale;
            incArr[1] = nTriInc;
            incArr[2] = nH0Inc;
            incArr[3] = nH1Inc;
            let tc = 0, h0c = 0, h1c = 0;
            for (let v = 0; v < V; v++) {
                incArr[offTriPtr + v] = tc;
                for (const t of vTris[v]) {
                    const o = offTris + tc * 5;
                    incArr[o + 0] = t[0] | (t[1] << 16);
                    incF32[o + 1] = t[2];
                    incF32[o + 2] = t[3];
                    incF32[o + 3] = t[4];
                    incF32[o + 4] = t[5];
                    tc++;
                }
                incArr[offH0Ptr + v] = h0c;
                for (const hg of vH0[v]) {
                    const o = offH0 + h0c * 2;
                    incArr[o + 0] = hg[0] | (hg[1] << 16);
                    incArr[o + 1] = hg[2] | (hg[3] << 16);
                    h0c++;
                }
                incArr[offH1Ptr + v] = h1c;
                for (const hg of vH1[v]) {
                    const o = offH1 + h1c * 2;
                    incArr[o + 0] = hg[0] | (hg[1] << 16);
                    incArr[o + 1] = hg[2] | (hg[3] << 16);
                    h1c++;
                }
            }
            incArr[offTriPtr + V] = tc;
            incArr[offH0Ptr + V] = h0c;
            incArr[offH1Ptr + V] = h1c;
            this.cbShellIncBuf = track(makeBuf(device, incArr.byteLength, RO, "cbShellInc", incArr));
        } else {
            this.cbTetIndicesBuf = track(makeBuf(device, mMesh.tets.byteLength, RO, "cbTetIndices", mMesh.tets));
            this.cbTetDmInvBuf = track(makeBuf(device, mMesh.tetDmInv.byteLength, RO, "cbTetDmInv", mMesh.tetDmInv));
            this.cbTetVolBuf = track(makeBuf(device, mMesh.tetVolume.byteLength, RO, "cbTetVol", mMesh.tetVolume));
            const elemRowPtr = mMesh.vTetRowPtr;
            const elemCorners = mMesh.vTetCorner;
            const elemCsrArr = new Uint32Array(elemRowPtr.length + elemCorners.length);
            elemCsrArr.set(elemRowPtr, 0);
            elemCsrArr.set(elemCorners, elemRowPtr.length);
            this.cbElemCsrBuf = track(makeBuf(device, elemCsrArr.byteLength, RO, "cbElemCsr", elemCsrArr));
        }

        this.cbRestMassHData = new Float32Array(V * 5);
        this.cbStepAuxBuf = track(makeBuf(device, 17 * V * 4, RW, "cbStepAux"));
        this._cbLastStaticKey = "";

        // -----------------------------------------------------------------
        // CUDA-Faithful Broadphase Buffers (32x16x32 Hash + SE(3) + Narrowband, Morton-ordered)
        // -----------------------------------------------------------------
        const isManip = this.scene === "manipulation";
        const topoRings = isManip ? 1 : 2;
        const restExcl = this.isShell ? 0.0 : 0.0025;
        const { vtFiltOff, vtFiltTgt, eeFiltOff, eeFiltTgt } = buildContactFilters(mMesh, topoRings, restExcl);

        const offSurfVerts = 0;
        const offVtFiltOff = offSurfVerts + SV;
        const offVtFiltTgt = offVtFiltOff + vtFiltOff.length;
        const offEeFiltOff = offVtFiltTgt + vtFiltTgt.length;
        const offEeFiltTgt = offEeFiltOff + eeFiltOff.length;
        const offFaces = offEeFiltTgt + eeFiltTgt.length;
        const offEdges = offFaces + F * 3;
        const filtTotal = offEdges + E * 2;
        const filtArr = new Uint32Array(Math.max(4, filtTotal));
        filtArr.set(mMesh.surfaceIds, offSurfVerts);
        filtArr.set(vtFiltOff, offVtFiltOff);
        filtArr.set(vtFiltTgt, offVtFiltTgt);
        filtArr.set(eeFiltOff, offEeFiltOff);
        filtArr.set(eeFiltTgt, offEeFiltTgt);
        filtArr.set(mMesh.surfaceFacesGlobal, offFaces);
        filtArr.set(mMesh.surfaceEdgesGlobal, offEdges);

        // WHY: 1.5x outer pair headroom accommodates adaptive per-vertex outerR (and F2 caps safely on overflow);
        // narrowband only retains close pairs (<= 65% of vendor EE budget, floored at 131k for tet meshes).
        const maxOuterVt = Math.ceil(this.maxVtPairs * 1.5);
        const maxOuterEe = Math.ceil(this.maxEePairs * 1.5);
        const maxSubVt = this.maxVtPairs;
        const maxSubEe = Math.max(131072, Math.ceil(this.maxEePairs * 0.65));

        // Derive analytic tabletop box from vendor mesh.table geometry (avoid hardcoding dimensions in WGSL)
        let tableCenterY = 0, tableHalfX = 0, tableHalfY = 0, tableHalfZ = 0;
        if (mesh.table?.renderVertices?.length >= 6) {
            const rv = mesh.table.renderVertices;
            let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, z0 = Infinity, z1 = -Infinity;
            for (let i = 0; i < rv.length; i += 6) {
                const x = rv[i], y = rv[i + 1], z = rv[i + 2];
                if (x < x0) x0 = x; if (x > x1) x1 = x;
                if (y < y0) y0 = y; if (y > y1) y1 = y;
                if (z < z0) z0 = z; if (z > z1) z1 = z;
            }
            tableCenterY = 0.5 * (y0 + y1);
            tableHalfX = 0.5 * (x1 - x0);
            tableHalfY = 0.5 * (y1 - y0);
            tableHalfZ = 0.5 * (z1 - z0);
        }
        this.tableBox = { tableCenterY, tableHalfX, tableHalfY, tableHalfZ };

        const offUnsortedE = F * 10;
        const offHotF = offUnsortedE + E * 10;
        const offHotE = offHotF + F * 4;
        const offSortedF = offHotE + E * 4;
        const offSortedE = offSortedF + F * 12;
        const offNbF = offSortedE + E * 8;
        const offNbE = offNbF + F * 4;
        const primScratchFloats = Math.max(16, offNbE + E * 4);

        // outer_vt/ee are packed as 1 u32 (v|(fid<<16) / ea|(eb<<16)) — halves outer pair traffic!
        const offOuterEe = maxOuterVt;
        const offGradVt = offOuterEe + maxOuterEe;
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

        this.bpUniformAB = new ArrayBuffer(160);
        this.bpUniformBuf = track(makeBuf(device, 160, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, "bpUniforms"));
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
        this.bpHashBuf = track(makeBuf(device, 98312 * 4, RW, "bpHash"));
        this.bpPrimScratchBuf = track(makeBuf(device, primScratchFloats * 4, RW, "bpPrimScratch"));
        this.bpRefBuf = track(makeBuf(device, 14 * V * 4, RW, "bpRef"));
        this.bpPairsBuf = track(makeBuf(device, pairsTotalU32 * 4, RW, "bpPairs"));

        this._bpZeroMeta = new Uint32Array(128);
        this._bpZeroCounts = new Uint32Array(32768);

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

        // Broadphase bind groups (Morton-ordered cbPosBuf / cbVelBuf)
        this.bgBpPrepareStep = mkBGL(bpPipes.bglPrep, [
            [0, this.uniformBuf],
            [1, this.cbPosBuf],
            [2, this.cbVelBuf],
            [3, this.candidateBuf],
            [4, this.displacementBuf],
            [5, this.fractionsBuf],
            [6, this.cbStepAuxBuf],
            [7, this.bpMetaBuf],
            [8, this.scalarsBuf],
            [9, this.bpUniformBuf],
        ]);
        this.bgBpSe3 = mkBGL(bpPipes.bglSe3, [
            [0, this.bpUniformBuf],
            [1, this.cbPosBuf],
            [2, this.cbStepAuxBuf],
            [3, this.bpRefBuf],
            [4, this.bpMetaBuf],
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
            [7, this.cbStepAuxBuf],
        ]);
        this.bgBpPrefix = mkBGL(bpPipes.bglPrefix, [[0, this.bpHashBuf]]);
        this.bgBpQuery = mkBGL(bpPipes.bglQuery, [
            [0, this.bpUniformBuf],
            [1, this.candidateBuf],
            [2, this.bpFiltBuf],
            [3, this.bpPrimScratchBuf],
            [4, this.bpHashBuf],
            [5, this.bpPairsBuf],
            [6, this.bpMetaBuf],
            [7, this.bpRefBuf],
        ]);
        this.bgBpNb = mkBGL(bpPipes.bglNb, [
            [0, this.bpUniformBuf],
            [1, this.cbPosBuf],
            [2, this.candidateBuf],
            [3, this.bpFiltBuf],
            [4, this.bpRefBuf],
            [5, this.bpPrimScratchBuf],
            [6, this.bpMetaBuf],
            [7, this.cbStepAuxBuf],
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
            [3, this.bpPairsBuf],
            [4, this.bpMetaBuf],
            [5, this.fractionsBuf],
        ]);
        this.bgBpCm = mkBGL(bpPipes.bglCm, [
            [0, this.bpUniformBuf],
            [1, this.candidateBuf],
            [2, this.displacementBuf],
            [3, this.fractionsBuf],
            [4, this.bpRefBuf],
            [5, this.bpMetaBuf],
        ]);
        this.bgBpPredInit = mkBGL(bpPipes.bglPredInit, [
            [0, this.bpUniformBuf],
            [1, this.candidateBuf],
            [2, this.cbStepAuxBuf],
            [3, this.displacementBuf],
            [4, this.fractionsBuf],
        ]);
        this.bgBpCf = mkBGL(bpPipes.bglCf, [
            [0, this.uniformBuf],
            [1, this.cbPosBuf],
            [2, this.cbVelBuf],
            [3, this.candidateBuf],
            [4, this.displacementBuf],
            [5, this.fractionsBuf],
            [6, this.bpRefBuf],
            [7, this.bpMetaBuf],
        ]);

        // Fused Gradient + 3x3 Hessian + Vertex Energy bind groups (Morton-ordered)
        if (!this.isShell) {
            this.bgCbTetGH = mkBG(cbPipes.pTetGradHdiag, [
                [0, this.uniformBuf],
                [1, this.cbTlParamsBuf],
                [2, this.scalarsBuf],
                [3, this.candidateBuf],
                [4, this.cbTetIndicesBuf],
                [5, this.cbTetDmInvBuf],
                [6, this.cbTetVolBuf],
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
                [7, this.cbGradPBuf],
            ]);
        } else {
            this.bgCbGatherVe = mkBG(cbPipes.pGatherVeShell, [
                [0, this.uniformBuf],
                [1, this.cbShellIncBuf],
                [2, this.scalarsBuf],
                [3, this.contactHeadsBuf],
                [4, this.cbContribsBuf],
                [5, this.candidateBuf],
                [6, this.cbStepAuxBuf],
                [7, this.cbGradPBuf],
            ]);
        }

        this.bgCbContactVTEEGH = mkBG(cbPipes.pContactVTEEGradHdiag, [
            [0, this.uniformBuf],
            [1, this.bpContactParamsBuf],
            [2, this.scalarsBuf],
            [3, this.candidateBuf],
            [4, this.cbPosBuf],
            [5, this.bpPairsBuf],
            [6, this.bpMetaBuf],
            [7, this.contactHeadsBuf],
            [8, this.cbContribsBuf],
        ]);
        this.bgCbRmsPartial = mkBG(cbPipes.pRmsPartial, [
            [0, this.uniformBuf],
            [1, this.cbGradPBuf],
            [2, this.rmsPartialBuf],
        ]);

        // Two-Level Additive SPD Preconditioned L-BFGS bind groups (packed S^p CSR)
        // M^{-1} = c0 * P^{-1} + c1 * S^p * (S^p P)^{-1} * S^p
        this.bgTlSmooth2Post = mkBG(cbPipes.pTlSmooth2Post, [
            [0, this.cbTlParamsBuf],
            [1, this.cbS2CsrBuf],
            [2, this.cbTlBufA],
            [3, this.displacementBuf],
            [4, this.fractionsBuf],
        ]);
        this.bgTlIter0Fused = mkBG(cbPipes.pTlIter0Fused, [
            [0, this.uniformBuf],
            [1, this.cbParamsBuf],
            [2, this.cbTlParamsBuf],
            [3, this.cbS2CsrBuf],
            [4, this.candidateBuf],
            [5, this.cbGradPBuf],
            [6, this.cbVecsBuf],
            [7, this.cbStateBuf],
            [8, this.cbTlBufA],
            [9, this.displacementBuf],
        ]);
        this.bgTlReduce = mkBG(cbPipes.pTlSmooth2Reduce, [
            [0, this.uniformBuf],
            [1, this.cbTlParamsBuf],
            [2, this.cbS2CsrBuf],
            [3, this.candidateBuf],
            [4, this.cbGradPBuf],
            [5, this.cbInvGTilBuf],
            [6, this.cbVecsBuf],
            [7, this.cbStateBuf],
            [8, this.cbPartialsBuf],
        ]);
        this.bgCbFinishSolve = mkBG(cbPipes.pFinishSolve, [
            [0, this.cbParamsBuf],
            [1, this.cbPartialsBuf],
            [2, this.cbStateBuf],
        ]);
        this.bgTlApplyPre = mkBG(cbPipes.pTlApplyPre, [
            [0, this.uniformBuf],
            [1, this.cbTlParamsBuf],
            [2, this.candidateBuf],
            [3, this.cbGradPBuf],
            [4, this.cbInvGTilBuf],
            [5, this.cbVecsBuf],
            [6, this.cbStateBuf],
            [7, this.cbTlBufA],
            [8, this.displacementBuf],
        ]);

        // Morton step utilities (damp, diag finish/measure, unpermute, engine-swap sync)
        this.bgCbDampVel = mkBG(cbPipes.pDampVelocity, [
            [0, this.uniformBuf],
            [1, this.displacementBuf],
            [2, this.cbGraphCsrBuf],
            [3, this.cbVelBuf],
        ]);
        this.bgCbFinishStep = mkBG(cbPipes.pFinishStep, [
            [0, this.uniformBuf],
            [1, this.cbPosBuf],
            [2, this.candidateBuf],
            [3, this.cbVelBuf],
            [4, this.displacementBuf],
        ]);
        this.bgCbMeasureStep = mkBG(cbPipes.pMeasureStep, [
            [0, this.uniformBuf],
            [1, this.scalarsBuf],
            [2, this.cbPosBuf],
            [3, this.cbVelBuf],
            [4, this.isShell ? this.elementIndicesBuf : this.cbTetIndicesBuf],
            [5, this.isShell ? this.inverseRestBuf : this.cbTetDmInvBuf],
        ]);
        this.bgCbUnpermutePos = mkBG(cbPipes.pUnpermutePos, [
            [0, this.uniformBuf],
            [1, this.cbPermBuf],
            [2, this.cbPosBuf],
            [3, this.posBuf],
        ]);
        this.bgCbPermuteIn = mkBG(cbPipes.pPermuteIn, [
            [0, this.uniformBuf],
            [1, this.cbPermBuf],
            [2, this.posBuf],
            [3, this.velBuf],
            [4, this.cbPosBuf],
            [5, this.cbVelBuf],
            [6, this.candidateBuf],
        ]);
        this.bgCbPermuteOut = mkBG(cbPipes.pPermuteOut, [
            [0, this.uniformBuf],
            [1, this.cbPermBuf],
            [2, this.cbPosBuf],
            [3, this.cbVelBuf],
            [4, this.posBuf],
            [5, this.velBuf],
            [6, this.candidateBuf],
        ]);

        this._uploadStaticH();
        this._uploadTlParams();
        this._uploadBpUniforms();
        this._resetBroadphaseState();
    }

    _uploadCbParams() {
        if (!this.cbParamsBuf) return;
        const maxIter = Math.max(1, Math.round(this.params.iterations));
        if (maxIter === this._bakedMaxIter) return;
        this._bakedMaxIter = maxIter;
        const ab = new ArrayBuffer(32);
        const u32 = new Uint32Array(ab);
        const f32 = new Float32Array(ab);
        u32[0] = this.cbReduceWgs;
        f32[1] = 0.85;
        f32[2] = 2.0;
        f32[3] = this.cbGammaMax;
        f32[4] = this.maxVertDisp;
        u32[5] = maxIter;
        this.device.queue.writeBuffer(this.cbParamsBuf, 0, ab);
    }

    _uploadTlParams() {
        if (!this.cbTlParamsBuf) return;
        if (this.tlConfig.w !== this._bakedTlW || this.tlConfig.p !== this._bakedTlP) {
            throw new Error(
                `tlConfig.(w, p) is baked into cbS2Csr at construction (${this._bakedTlW}, ${this._bakedTlP}); ` +
                `runtime change to (${this.tlConfig.w}, ${this.tlConfig.p}) is unsupported`
            );
        }
        const ab = new ArrayBuffer(32);
        const u32 = new Uint32Array(ab);
        const f32 = new Float32Array(ab);
        u32[0] = this.mesh.vertexCount;
        f32[1] = this.tlConfig.c0;
        f32[2] = this.tlConfig.c1;
        f32[3] = this.maxVertDisp;
        f32[4] = this.tlConfig.volHScale;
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

        // WHY: 0.49 < 0.5 ensures two vertices moving up to calmOuterR each stay within queryRadius - clothRadius;
        // shells cap at 4.5 m/s * dt (= 15 mm at dt=1/300) per pass while closed 3D tet surfaces cap at
        // 1.8x calmOuterR because outer EE pairs grow quadratically with radius on solid meshes (F2 caps on overflow).
        const queryRadius = Math.max(baseQueryRadius, 0.28 * this.restMaxEdge);
        const calmOuterR = 0.49 * Math.max(queryRadius - clothRadius, 0.002);
        const maxOuterR = this.isShell ? Math.max(calmOuterR * 1.5, 4.5 * dt) : calmOuterR * 1.8;

        u32[0] = L.V; u32[1] = L.F; u32[2] = L.E; u32[3] = L.SV;
        u32[4] = L.maxOuterVt; u32[5] = L.maxOuterEe; u32[6] = L.maxSubVt; u32[7] = L.maxSubEe;
        f32[8] = maxOuterR; f32[9] = clothRadius; f32[10] = datGamma; f32[11] = calmOuterR;
        f32[12] = edgeEps; u32[13] = L.wgV; u32[14] = L.wgF; u32[15] = L.wgE;
        u32[16] = L.wgSV; u32[17] = L.wgFE; u32[18] = L.offSurfVerts; u32[19] = L.offVtFiltOff;
        u32[20] = L.offVtFiltTgt; u32[21] = L.offEeFiltOff; u32[22] = L.offEeFiltTgt; u32[23] = L.offFaces;
        u32[24] = L.offEdges; u32[25] = L.offUnsortedE; u32[26] = L.offSortedF; u32[27] = L.offSortedE;
        u32[28] = L.offNbF; u32[29] = L.offNbE; u32[30] = L.offOuterEe; u32[31] = L.offGradVt;
        u32[32] = L.offGradEe; u32[33] = L.offDatVt; u32[34] = L.offDatEe; f32[35] = gravDisp;
        f32[36] = this.tableBox.tableCenterY; f32[37] = this.tableBox.tableHalfX;
        f32[38] = this.tableBox.tableHalfY;   f32[39] = this.tableBox.tableHalfZ;
        this.device.queue.writeBuffer(this.bpUniformBuf, 0, this.bpUniformAB);
    }

    _resetBroadphaseState() {
        if (!this.bpMetaBuf) return;
        this._bpNeedsInit = true;
        this.device.queue.writeBuffer(this.bpMetaBuf, 0, this._bpZeroMeta);
        this.device.queue.writeBuffer(this.bpHashBuf, 0, this._bpZeroCounts);
    }

    _uploadStaticH() {
        if (!this.cbStepAuxBuf || !this.mMesh) return;
        const mMesh = this.mMesh;
        const V = mMesh.vertexCount;
        const rest = mMesh.restPositions;
        const mass = mMesh.vertexMass;

        let staticKey;
        const sh = new Float32Array(V);

        if (this.isShell && mMesh.shell) {
            const isManip = this.scene === "manipulation";
            const mu = isManip ? 25.0 : 20.0;
            const bulk = isManip ? 65.0 : 60.0;
            staticKey = `shell:${mu}:${bulk}`;
            if (staticKey === this._cbLastStaticKey) return;
            this._cbLastStaticKey = staticKey;

            const elemIds = mMesh.shell.indices;
            const invRest = mMesh.shell.inverseRest;
            const weights = mMesh.shell.weights;
            const F = mMesh.surfaceFaceCount;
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
        } else if (mMesh.tetDmInv) {
            const mu = this.params.youngModulus / (2.0 * (1.0 + this.params.poissonRatio));
            staticKey = `tet:${mu}`;
            if (staticKey === this._cbLastStaticKey) return;
            this._cbLastStaticKey = staticKey;

            const T = mMesh.tetCount;
            const tets = mMesh.tets;
            const dmInv = mMesh.tetDmInv;
            const vol = mMesh.tetVolume;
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
        // Translate external grab.vertex (original ID) -> internal Morton vertex ID when in cblbfgs mode
        if (this.engine === "cblbfgs" && this.invPerm && this.grab.active && this.grab.vertex < this.mesh.vertexCount) {
            this._grabVertBuf[0] = this.invPerm[this.grab.vertex];
            this.device.queue.writeBuffer(this.uniformBuf, 112, this._grabVertBuf);
        }
        this._uploadCbParams();
        this._uploadStaticH();
        this._uploadTlParams();
        this._uploadBpUniforms();
    }

    reset() {
        super.reset();
        if (this.cbPosBuf) {
            this.device.queue.writeBuffer(this.cbPosBuf, 0, this.mRestPositions);
            this.device.queue.writeBuffer(this.candidateBuf, 0, this.mRestPositions);
            this.device.queue.writeBuffer(this.cbVelBuf, 0, this._cbZeroVel);
        }
        this._resetBroadphaseState();
    }

    setEngine(mode) {
        if (mode !== "cblbfgs" && mode !== "nedo") {
            throw new Error(`Unknown engine mode: ${mode}`);
        }
        if (mode !== this.engine) {
            this.engine = mode;
            // Reset mid-substep state so switching engines never skips iter 0 or reads
            // uninitialized per-step buffers prepared by the previous engine.
            this.phase = "idle";
            this.iterIndex = 0;
            if (this.cbPipes && this.bgCbPermuteIn && this.bgCbPermuteOut) {
                const enc = this.device.createCommandEncoder({ label: "cb_engine_sync" });
                const pass = enc.beginComputePass();
                if (mode === "cblbfgs") {
                    pass.setPipeline(this.cbPipes.pPermuteIn);
                    pass.setBindGroup(0, this.bgCbPermuteIn);
                } else {
                    pass.setPipeline(this.cbPipes.pPermuteOut);
                    pass.setBindGroup(0, this.bgCbPermuteOut);
                }
                pass.dispatchWorkgroups(this.wgVerts64);
                pass.end();
                this.device.queue.submit([enc.finish()]);
            }
            if (mode === "cblbfgs") {
                this._resetBroadphaseState();
            }
            this.uploadUniforms();
            this._resetGpuTime();
        }
        globalThis.__FAST_CLOTH_DEFAULT_ENGINE = mode;
    }

    // GPU-conditional outer 16^3 hash OR inner narrowband refresh (1 unconditional dispatch when clean!)
    encodeBpRefresh(pass, isInnerExpand) {
        const bp = this.bpPipes;
        const ind = this.bpIndirectBuf;

        // 1. Single indirect dispatcher for both outer hash and inner narrowband
        pass.setPipeline(bp.pSetOuterIndirect);
        pass.setBindGroup(0, this.bgBpSe3Ind);
        pass.dispatchWorkgroups(1);

        // 2. Conditional Outer 16^3 Counting-Sort Spatial Hash (emits grad/dat directly)
        pass.setBindGroup(0, this.bgBpHash);
        pass.setPipeline(isInnerExpand ? bp.pHashPrepExpand : bp.pHashPrepBuild);
        pass.dispatchWorkgroupsIndirect(ind, BP_IND_HASH_PREP);
        pass.setPipeline(bp.pHashKeysHist);
        pass.dispatchWorkgroupsIndirect(ind, BP_IND_HASH_PRIM);
        pass.setPipeline(bp.pHashPrefixFused);
        pass.setBindGroup(0, this.bgBpPrefix);
        pass.dispatchWorkgroupsIndirect(ind, BP_IND_PREFIX_2);
        pass.setPipeline(bp.pHashScatter);
        pass.setBindGroup(0, this.bgBpHash);
        pass.dispatchWorkgroupsIndirect(ind, BP_IND_HASH_PRIM);

        pass.setPipeline(bp.pHashQueryVTEE);
        pass.setBindGroup(0, this.bgBpQuery);
        pass.dispatchWorkgroupsIndirect(ind, BP_IND_QUERY_VTEE);

        // 3. Conditional Inner-Only Narrowband Compaction (skipped when outer ran or clean!)
        pass.setBindGroup(0, this.bgBpNb);
        pass.setPipeline(isInnerExpand ? bp.pNbPrepExpand : bp.pNbPrepBuild);
        pass.dispatchWorkgroupsIndirect(ind, BP_IND_NB_PREP);
        pass.setPipeline(bp.pNbBuildAabbs);
        pass.dispatchWorkgroupsIndirect(ind, BP_IND_NB_AABBS);

        pass.setPipeline(bp.pNbCompactVTEE);
        pass.setBindGroup(0, this.bgBpCompact);
        pass.dispatchWorkgroupsIndirect(ind, BP_IND_NB_VTEE);

        // 4. Direct 1-WG Finalize (early-returns when clean; avoids Indirect+Storage conflict)
        pass.setPipeline(bp.pNbFinalize);
        pass.setBindGroup(0, this.bgBpFin);
        pass.dispatchWorkgroups(1);
    }

    encodePrepareStep(pass) {
        if (this.engine !== "cblbfgs" || !this.bpPipes) {
            return super.encodePrepareStep(pass);
        }
        const bp = this.bpPipes;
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
        if (this.targetIterations !== this._bakedMaxIter) this._uploadCbParams();
        this.iterIndex = 0;

        // 1. Fused step prep: body contact + inertial + stepAux pack + meta/scalar reset + pred disp/frac init
        pass.setPipeline(bp.pPrepareStep);
        pass.setBindGroup(0, this.bgBpPrepareStep);
        pass.dispatchWorkgroups(this.wgVerts64);

        // 2. Optional incremental GPU SE(3) rigid recentering (tet bodies only; cooldown-latched on reject)
        if (this.useSe3) {
            pass.setBindGroup(0, this.bgBpSe3);
            pass.setPipeline(bp.pSe3MeansCheck);
            pass.dispatchWorkgroups(this.wgVerts64);

            pass.setBindGroup(0, this.bgBpSe3Ind);
            pass.setPipeline(bp.pSe3Decide);
            pass.dispatchWorkgroups(1);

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

        // 3. Only build pre-predictor broadphase on first step after reset/engine-swap!
        if (this._bpNeedsInit) {
            this.encodeBpRefresh(pass, false);
            this._bpNeedsInit = false;
        }

        // 4. Predictor DAT Pass 1 (disp & frac already initialized by bp_prepare_step)
        pass.setPipeline(bp.pDatTruncVTEE);
        pass.setBindGroup(0, this.bgBpDat);
        pass.dispatchWorkgroupsIndirect(ind, BP_IND_DAT_VTEE);

        pass.setBindGroup(0, this.bgBpCm);
        pass.setPipeline(bp.pCommitAndCheck);
        pass.dispatchWorkgroups(this.wgVerts64);

        // 5. Post-predictor refresh (outer/narrowband build if predictor exited)
        this.encodeBpRefresh(pass, false);

        // 5b. Conditional Predictor Pass 2 (0 workgroups unless Pass 1 hit a ball budget):
        // preserves momentum across ball-boundary crossings on fast drag and free-fall.
        pass.setPipeline(bp.pPredInitDisp);
        pass.setBindGroup(0, this.bgBpPredInit);
        pass.dispatchWorkgroupsIndirect(ind, BP_IND_PRED_V);

        pass.setPipeline(bp.pDatTruncVTEE);
        pass.setBindGroup(0, this.bgBpDat);
        pass.dispatchWorkgroupsIndirect(ind, BP_IND_PRED_DAT);

        pass.setPipeline(bp.pCommitAndCheck);
        pass.setBindGroup(0, this.bgBpCm);
        pass.dispatchWorkgroupsIndirect(ind, BP_IND_PRED_V);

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
            if (!this.isShell) {
                pass.setPipeline(cb.pTetGradHdiag);
                pass.setBindGroup(0, this.bgCbTetGH);
                pass.dispatchWorkgroups(this.wgTets64);
            }

            // Single fused narrowband VT + undirected EE contact grad + 3x3 Hessian!
            pass.setPipeline(cb.pContactVTEEGradHdiag);
            pass.setBindGroup(0, this.bgCbContactVTEEGH);
            pass.dispatchWorkgroupsIndirect(ind, BP_IND_GRAD_VTEE);

            // Single fused Shell Elasticity / Tet Gather + Contact List + Vertex Energy + Body Contact + StaticH!
            pass.setPipeline(this.isShell ? cb.pGatherVeShell : cb.pGatherVeTet);
            pass.setBindGroup(0, this.bgCbGatherVe);
            pass.dispatchWorkgroups(this.wgVerts64);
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

    encodeOneCblbfgsIteration(pass, fuseFinish = false) {
        const cb = this.cbPipes;
        const bp = this.bpPipes;
        const ind = this.bpIndirectBuf;

        // 1. Fused S^p(g, P) + pre-invert + Two-Level SPD Compact L-BFGS (M = 6)
        if (this.iterIndex === 0) {
            pass.setPipeline(cb.pTlIter0Fused);
            pass.setBindGroup(0, this.bgTlIter0Fused);
            pass.dispatchWorkgroups(this.wgVerts64);
        } else {
            pass.setPipeline(cb.pTlSmooth2Reduce);
            pass.setBindGroup(0, this.bgTlReduce);
            pass.dispatchWorkgroups(this.cbReduceWgs);

            pass.setPipeline(cb.pFinishSolve);
            pass.setBindGroup(0, this.bgCbFinishSolve);
            pass.dispatchWorkgroups(1);

            pass.setPipeline(cb.pTlApplyPre);
            pass.setBindGroup(0, this.bgTlApplyPre);
            pass.dispatchWorkgroups(this.wgVerts64);
        }

        // 2. Single-dispatch S^p smooth + combine with local/history disp + trust cap + frac=1
        pass.setPipeline(cb.pTlSmooth2Post);
        pass.setBindGroup(0, this.bgTlSmooth2Post);
        pass.dispatchWorkgroups(this.wgVerts64);

        // 3. Single fused narrowband VT + undirected EE DAT truncation & commit (fused with finishStep on last iter)
        pass.setPipeline(bp.pDatTruncVTEE);
        pass.setBindGroup(0, this.bgBpDat);
        pass.dispatchWorkgroupsIndirect(ind, BP_IND_DAT_VTEE);

        if (fuseFinish) {
            pass.setPipeline(bp.pCommitAndFinish);
            pass.setBindGroup(0, this.bgBpCf);
            pass.dispatchWorkgroups(this.wgVerts64);
        } else {
            pass.setPipeline(bp.pCommitAndCheck);
            pass.setBindGroup(0, this.bgBpCm);
            pass.dispatchWorkgroups(this.wgVerts64);
        }
    }

    encodeOneNeDOIteration(pass) {
        if (this.engine === "cblbfgs" && this.cbPipes) {
            this.encodeOneCblbfgsIteration(pass, false);
        } else {
            super.encodeOneNeDOIteration(pass);
        }
    }

    // Live GPU time per substep (this.gpuMsPerStep) for the HUD. The viewer runs the sim in real
    // time with small batches, so wall-clock latency says little about solver speed; instead each
    // L-BFGS batch pass (outside benchmarks) carries begin/end timestamps when the device has
    // "timestamp-query". Stays null otherwise, and for the NeDO engine (vendor-encoded pass).
    // this.gpuBusyFraction = GPU ms per substep x substeps completed per wall-clock second: the share
    // of real time the GPU spends on the solver. Well below 1 (e.g. real-time playback) means the GPU
    // idles between batches, and macOS may then run it at reduced clocks.
    _acquireGpuTimerSlot() {
        if (this._benchmarking) return null;
        if (this._gpuTimer === undefined) {
            this._gpuTimer = null;
            this.gpuMsPerStep = null;
            this.gpuBusyFraction = null;
            if (this.device.features.has("timestamp-query")) {
                const slots = [];
                for (let i = 0; i < 4; i++) {
                    const slot = {
                        querySet: this.device.createQuerySet({ type: "timestamp", count: 2 }),
                        resolveBuf: makeBuf(this.device, 16, GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC, "gpuTimerResolve"),
                        readBuf: makeBuf(this.device, 16, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, "gpuTimerRead"),
                    };
                    this.allBuffers.push(slot.resolveBuf, slot.readBuf);
                    slots.push(slot);
                }
                this._gpuTimer = { all: slots, free: [...slots], accNs: 0, accIters: 0, wallSteps: 0, wallStart: performance.now(), generation: 0 };
            }
        }
        return this._gpuTimer?.free.pop() ?? null;
    }

    _readGpuTimer(slot, iterationsRun) {
        const timer = this._gpuTimer;
        const generation = timer.generation;
        slot.readBuf.mapAsync(GPUMapMode.READ).then(() => {
            const [t0, t1] = new BigUint64Array(slot.readBuf.getMappedRange());
            slot.readBuf.unmap();
            timer.free.push(slot);
            if (generation !== timer.generation || t1 <= t0 || iterationsRun === 0) return;
            timer.accNs += Number(t1 - t0);
            timer.accIters += iterationsRun;
            // Publish once ~100 iterations (~20 substeps at K=5) have been measured
            if (timer.accIters >= 100) {
                const itersPerStep = Math.max(1, Math.round(this.params.iterations));
                this.gpuMsPerStep = (timer.accNs / timer.accIters) * itersPerStep * 1e-6;
                const stepsPerSec = timer.wallSteps / Math.max(1e-3, (performance.now() - timer.wallStart) * 1e-3);
                this.gpuBusyFraction = Math.min(1, this.gpuMsPerStep * stepsPerSec * 1e-3);
                this._clearGpuTimerWindow();
            }
        }).catch(() => {});
    }

    _clearGpuTimerWindow() {
        const timer = this._gpuTimer;
        timer.accNs = 0;
        timer.accIters = 0;
        timer.wallSteps = 0;
        timer.wallStart = performance.now();
    }

    _resetGpuTime() {
        if (!this._gpuTimer) return;
        this._gpuTimer.generation++;
        this._clearGpuTimerWindow();
        this.gpuMsPerStep = null;
        this.gpuBusyFraction = null;
    }

    destroy() {
        for (const slot of this._gpuTimer?.all ?? []) slot.querySet.destroy();
        super.destroy();
    }

    advanceSteps(maxIterations, maxSteps, wantReadback = false) {
        if (this.engine !== "cblbfgs" || !this.cbPipes || !this.bpPipes) {
            return super.advanceSteps(maxIterations, maxSteps, wantReadback);
        }
        const enc = this.device.createCommandEncoder({ label: "cblbfgs_batch" });
        const timerSlot = this._acquireGpuTimerSlot();
        const pass = enc.beginComputePass({
            label: "cblbfgs_compute",
            ...(timerSlot && {
                timestampWrites: { querySet: timerSlot.querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
            }),
        });
        let remIters = Math.max(1, maxIterations);
        let stepsCompleted = 0;
        let iterationsRun = 0;
        const canReadback = wantReadback && !this.readbackPending;
        let didMeasure = false;

        while (remIters > 0 && stepsCompleted < maxSteps) {
            if (this.phase === "idle") this.encodePrepareStep(pass);
            const remStep = this.targetIterations - this.iterIndex;
            const n = Math.min(remIters, remStep);
            const finishesStep = this.iterIndex + n >= this.targetIterations;
            const isLastStepInBatch =
                stepsCompleted + 1 >= maxSteps ||
                remIters - n < Math.max(1, Math.round(this.params.iterations)) ||
                this.needsPerStepUniform;
            const doDiag = canReadback && finishesStep && isLastStepInBatch;

            for (let e = 0; e < n; e++) {
                const fuseFinish = e === n - 1 && finishesStep && !doDiag;
                this.encodeOneCblbfgsIteration(pass, fuseFinish);
                this.iterIndex++;
                iterationsRun++;
                if (this.iterIndex < this.targetIterations || doDiag) {
                    // Refresh broadphase periodically mid-step (first at min(2, floor(K/2)), then
                    // every 3 iters so every K >= 2 gets a mid-step refresh). Diagnostic substeps
                    // follow the exact same mid-step cadence and refresh at iterIndex === K only
                    // to measure an exact final gradRMS.
                    const firstRefresh = Math.min(2, this.targetIterations >> 1);
                    const midRefresh = this.iterIndex < this.targetIterations &&
                        this.iterIndex >= firstRefresh &&
                        ((this.iterIndex - firstRefresh) % 3 === 0);
                    if (midRefresh || (doDiag && this.iterIndex === this.targetIterations)) {
                        this.encodeDetect(pass, "cand");
                    }
                    this.encodeGradient(pass);
                }
            }
            remIters -= n;
            if (finishesStep) {
                if (doDiag) {
                    this.encodeGradientRms(pass);
                    pass.setPipeline(this.cbPipes.pFinishStep);
                    pass.setBindGroup(0, this.bgCbFinishStep);
                    pass.dispatchWorkgroups(this.wgVerts64);
                }
                if (this.params.damping !== "off") {
                    pass.setPipeline(this.cbPipes.pDampVelocity);
                    pass.setBindGroup(0, this.bgCbDampVel);
                    pass.dispatchWorkgroups(this.wgVerts64);
                }
                if (doDiag) {
                    pass.setPipeline(this.cbPipes.pMeasureStep);
                    pass.setBindGroup(0, this.bgCbMeasureStep);
                    pass.dispatchWorkgroups(Math.max(this.wgTets64, this.wgVerts64));
                    didMeasure = true;
                }
                this.stepCount++;
                this.positionVersion++;
                this.phase = "idle";
                this.iterIndex = 0;
                stepsCompleted++;
                if (this.needsPerStepUniform || remIters < Math.max(1, Math.round(this.params.iterations))) {
                    break;
                }
            }
        }
        if (stepsCompleted > 0) {
            // Scatter Morton cbPosBuf -> original-order posBuf once per batch (~0.2 us/substep amortized)
            pass.setPipeline(this.cbPipes.pUnpermutePos);
            pass.setBindGroup(0, this.bgCbUnpermutePos);
            pass.dispatchWorkgroups(this.wgVerts64);
        }
        pass.end();
        if (didMeasure) {
            enc.copyBufferToBuffer(this.scalarsBuf, 0, this.scalarsReadBuf, 0, 112);
        }
        if (timerSlot) {
            enc.resolveQuerySet(timerSlot.querySet, 0, 2, timerSlot.resolveBuf, 0);
            enc.copyBufferToBuffer(timerSlot.resolveBuf, 0, timerSlot.readBuf, 0, 16);
        }
        this.device.queue.submit([enc.finish()]);
        if (didMeasure) {
            this._scheduleReadback();
        }
        if (this._gpuTimer && !this._benchmarking) this._gpuTimer.wallSteps += stepsCompleted;
        if (timerSlot) {
            this._readGpuTimer(timerSlot, iterationsRun);
        }
        return { stepsCompleted, iterationsRun };
    }

    _scheduleReadback() {
        this.readbackPending = true;
        const gen = this.resetGeneration;
        const step = this.stepCount;
        const simTime = step * this.params.timestep;
        this.scalarsReadBuf.mapAsync(GPUMapMode.READ).then(() => {
            if (gen !== this.resetGeneration) {
                this.scalarsReadBuf.unmap();
                this.readbackPending = false;
                return;
            }
            const range = this.scalarsReadBuf.getMappedRange();
            const f32 = new Float32Array(range);
            const u32 = new Uint32Array(range);
            const ly = u32[21];
            const tmpU = new Uint32Array([(ly ^ (ly & 0x80000000 ? 0x80000000 : 0xffffffff)) >>> 0]);
            const lowestY = new Float32Array(tmpU.buffer)[0];
            this.latestDiag = {
                step,
                simTime,
                gradRms: f32[1],
                vtPairs: u32[12],
                eePairs: u32[13],
                detections: u32[23],
                invertedTets: u32[20],
                lowestY,
                maxSpeed: Math.sqrt(Math.max(0, f32[22])),
                vtOverflow: u32[24] !== 0,
                eeOverflow: u32[25] !== 0,
                logScale: [f32[4], f32[5], f32[6]],
            };
            this.scalarsReadBuf.unmap();
            this.readbackPending = false;
        }).catch(() => {
            this.readbackPending = false;
        });
    }

    // Apples-to-apples pure GPU compute benchmark for either engine ("cblbfgs" | "nedo")
    async benchmarkEngine(...args) {
        this._benchmarking = true; // no live-timer timestamp writes inside timed benchmark batches
        try {
            return await this._runBenchmark(...args);
        } finally {
            this._benchmarking = false;
            this._resetGpuTime();
        }
    }

    async _runBenchmark(mode, nSteps = 300, warmup = 10, iters = this.params.iterations, batchSize = 10) {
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
        // Simulated time per second of wall-clock time (>1 = faster than real time)
        const realTimeFactor = (nSteps * this.params.timestep) / (elapsedMs / 1000.0);

        this.setEngine(prevEngine);
        this.params.iterations = prevIters;
        this.uploadUniforms();

        return {
            engine: mode,
            iters,
            steps: nSteps,
            elapsedMs,
            msPerSub,
            realTimeFactor,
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
