// =========================================================================
// DualEngineSolver: swaps cleanly between our fused pure-WGSL CB-LBFGS (M = 6)
// backend and NeDO's published WebGPU GNN backend across ALL 3 scenes
// (Manipulation T-shirt, Layered Cloth Sphere, Volumetric Squishy Ball) on
// the exact same mesh, physics energy, self-contact, BVH, DAT, and renderer.
// =========================================================================

import { DEFAULT_SIM_PARAMS, NedoSolver } from "./vendor/nedo_solver.js";
import { t as getNedoPipelines } from "./vendor/nedo_runtime.js";

const cblbfgsPipelineCache = new WeakMap();
let cachedWgslSource = null;

async function loadCblbfgsWgsl() {
    if (cachedWgslSource) return cachedWgslSource;
    const url = new URL("./shaders/cblbfgs.wgsl", import.meta.url);
    if (typeof process !== "undefined" && process.versions?.node) {
        const fs = await import("node:fs");
        cachedWgslSource = fs.readFileSync(url, "utf8");
    } else {
        const resp = await fetch(url);
        if (!resp.ok) throw new Error(`Failed to fetch cblbfgs.wgsl: HTTP ${resp.status}`);
        cachedWgslSource = await resp.text();
    }
    return cachedWgslSource;
}

async function getCblbfgsPipelines(device) {
    let cached = cblbfgsPipelineCache.get(device);
    if (!cached) {
        cached = (async () => {
            const code = await loadCblbfgsWgsl();
            const mod = device.createShaderModule({ label: "cblbfgs_wgsl", code });
            const info = await mod.getCompilationInfo();
            for (const msg of info.messages) {
                if (msg.type === "error") {
                    throw new Error(`cblbfgs.wgsl compile error (L${msg.lineNum}:${msg.linePos}): ${msg.message}`);
                }
            }
            const mk = (ep) =>
                device.createComputePipelineAsync({
                    label: ep,
                    layout: "auto",
                    compute: { module: mod, entryPoint: ep },
                });
            const [
                pTetGradHdiag,
                pContactVTGradHdiag,
                pContactEEGradHdiag,
                pGatherGradHdiag,
                pGatherShellGradHdiag,
                pSmoothVec3,
                pVertexEnergyHdiag,
                pApplyIter0,
                pReduce,
                pFinishSolve,
                pApplyDatInit,
            ] = await Promise.all([
                mk("cb_tet_grad_hdiag"),
                mk("cb_contact_vt_grad_hdiag"),
                mk("cb_contact_ee_grad_hdiag"),
                mk("cb_gather_grad_hdiag"),
                mk("cb_gather_shell_grad_hdiag"),
                mk("cb_smooth_vec3"),
                mk("cb_vertex_energy_hdiag"),
                mk("cblbfgs_apply_iter0_dat_init"),
                mk("cblbfgs_reduce"),
                mk("cblbfgs_finish_solve"),
                mk("cblbfgs_apply_dat_init"),
            ]);
            return {
                pTetGradHdiag,
                pContactVTGradHdiag,
                pContactEEGradHdiag,
                pGatherGradHdiag,
                pGatherShellGradHdiag,
                pSmoothVec3,
                pVertexEnergyHdiag,
                pApplyIter0,
                pReduce,
                pFinishSolve,
                pApplyDatInit,
            };
        })();
        cblbfgsPipelineCache.set(device, cached);
    }
    return cached;
}

function makeBuf(device, size, usage, label, initData) {
    const aligned = Math.max(16, (size + 3) & ~3);
    const buf = device.createBuffer({ label, size: aligned, usage });
    if (initData) device.queue.writeBuffer(buf, 0, initData);
    return buf;
}

const MAX_CONTRIBS = 262144;

export class DualEngineSolver extends NedoSolver {
    static async create(device, mesh, weights, params = {}) {
        const scene = mesh.scene;
        const useF16 = device.features.has("shader-f16");
        const [nedoPipes, cbPipes] = await Promise.all([
            getNedoPipelines(device, scene, useF16),
            getCblbfgsPipelines(device),
        ]);
        const solver = new DualEngineSolver(device, mesh, weights, scene, nedoPipes, cbPipes, params);
        globalThis.__activeDualSolver = solver;
        if (typeof globalThis.dispatchEvent === "function" && typeof CustomEvent !== "undefined") {
            globalThis.dispatchEvent(new CustomEvent("dual-solver-ready", { detail: { solver } }));
        }
        return solver;
    }

    constructor(device, mesh, weights, scene, nedoPipes, cbPipes, params = {}) {
        super(device, mesh, weights, scene, nedoPipes, params);
        this.cbPipes = cbPipes;
        this.isShell = "shell" in mesh;
        this.engine = globalThis.__FAST_CLOTH_DEFAULT_ENGINE || "cblbfgs";

        const V = mesh.vertexCount;
        const T = mesh.tetCount;
        const RW = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
        const RO = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
        const track = (b) => (this.allBuffers.push(b), b);

        this.wgVerts32 = Math.ceil(V / 32);

        // Compute median surface edge length for maxVertDisp trust cap
        const edges = mesh.surfaceEdgesGlobal;
        const rest = mesh.restPositions;
        const elens = new Float32Array(edges.length / 2);
        for (let e = 0; e < elens.length; e++) {
            const a = edges[e * 2] * 3;
            const b = edges[e * 2 + 1] * 3;
            elens[e] = Math.hypot(rest[b] - rest[a], rest[b + 1] - rest[a + 1], rest[b + 2] - rest[a + 2]);
        }
        elens.sort();
        const medEdge = elens.length > 0 ? elens[elens.length >> 1] : 0.01;
        const maxVertDisp = Math.max(2.0 * medEdge, 0.02);

        // Pre-allocate 7 tiny LbfgsParams uniform buffers (maxSlots = 0..6) so reduce
        // loops only over possible history slots with zero per-iteration writeBuffer calls!
        this.cbParamsBufs = [];
        for (let ms = 0; ms <= 6; ms++) {
            const ab = new ArrayBuffer(32);
            const u32 = new Uint32Array(ab);
            const f32 = new Float32Array(ab);
            u32[0] = this.wgVerts64;
            f32[1] = 0.85; // alpha0
            f32[2] = 2.0;  // clearThresh
            f32[3] = 8.0;  // gammaMax
            f32[4] = maxVertDisp;
            u32[5] = ms;   // maxSlots (statically uniform bound!)
            f32[6] = 0.55; // smoothA (degree-normalized 1-ring low-pass)
            f32[7] = 0.55; // smoothB
            this.cbParamsBufs.push(
                track(makeBuf(device, 32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, `cbParams_${ms}`, ab))
            );
        }
        this.cbParamsBuf = this.cbParamsBufs[6];

        this.cbStateBuf = track(makeBuf(device, 128 * 4, RW, "cbState"));
        this.cbVecsBuf = track(makeBuf(device, 14 * V * 12, RW, "cbVecs"));
        this.cbPartialsBuf = track(makeBuf(device, this.wgVerts64 * 64 * 4, RW, "cbPartials"));
        this.cbHdiagBuf = track(makeBuf(device, V * 24, RW, "cbHdiag"));
        this.cbSmoothTmpBuf = track(makeBuf(device, V * 12, RW, "cbSmoothTmp"));
        // Interleaved [gx, gy, gz, vx, vy, vz] per tet corner (6 floats * 4 corners * T)
        this.cbCornerGHBuf = track(makeBuf(device, Math.max(1, T) * 96, RW, "cbCornerGH"));
        // Lock-free contact contribution nodes carrying both grad + Sym3 Hessian (40 bytes/node)
        this.cbContribsBuf = track(makeBuf(device, MAX_CONTRIBS * 40, GPUBufferUsage.STORAGE, "cbContribs"));
        this.cbRestMassHData = new Float32Array(V * 5);
        this.cbRestMassHBuf = track(makeBuf(device, V * 20, RO, "cbRestMassH"));
        this._cbLastStaticKey = "";

        const mkBG = (pipe, entries) =>
            device.createBindGroup({
                layout: pipe.getBindGroupLayout(0),
                entries: entries.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
            });

        // Fused Gradient + 3x3 Hessian bind groups
        if (!this.isShell) {
            this.bgCbTetGH = mkBG(cbPipes.pTetGradHdiag, [
                [0, this.uniformBuf],
                [1, this.scalarsBuf],
                [2, this.candidateBuf],
                [3, this.elementIndicesBuf],
                [4, this.inverseRestBuf],
                [5, this.elementWeightsBuf],
                [6, this.cbCornerGHBuf],
            ]);
            this.bgCbGatherGH = mkBG(cbPipes.pGatherGradHdiag, [
                [0, this.uniformBuf],
                [1, this.cbCornerGHBuf],
                [2, this.elementRowPtrBuf],
                [3, this.elementCornersBuf],
                [4, this.contactHeadsBuf],
                [5, this.cbContribsBuf],
                [6, this.gradBuf],
                [7, this.cbHdiagBuf],
            ]);
        } else {
            this.bgCbGatherShellGH = mkBG(cbPipes.pGatherShellGradHdiag, [
                [0, this.uniformBuf],
                [1, this.cornerGradBuf],
                [2, this.elementRowPtrBuf],
                [3, this.elementCornersBuf],
                [4, this.contactHeadsBuf],
                [5, this.cbContribsBuf],
                [6, this.gradBuf],
                [7, this.cbHdiagBuf],
            ]);
        }

        this.bgCbContactVTGH = mkBG(cbPipes.pContactVTGradHdiag, [
            [0, this.uniformBuf],
            [1, this.scalarsBuf],
            [2, this.candidateBuf],
            [3, this.posBuf],
            [4, this.facesGlobalBuf],
            [5, this.vtVBuf],
            [6, this.vtFBuf],
            [7, this.contactHeadsBuf],
            [8, this.cbContribsBuf],
        ]);
        this.bgCbContactEEGH = mkBG(cbPipes.pContactEEGradHdiag, [
            [0, this.uniformBuf],
            [1, this.scalarsBuf],
            [2, this.candidateBuf],
            [3, this.posBuf],
            [4, this.edgesGlobalBuf],
            [5, this.ee0Buf],
            [6, this.ee1Buf],
            [7, this.contactHeadsBuf],
            [8, this.cbContribsBuf],
        ]);
        this.bgCbVertexEnergyH = mkBG(cbPipes.pVertexEnergyHdiag, [
            [0, this.uniformBuf],
            [1, this.candidateBuf],
            [2, this.inertialBuf],
            [3, this.posBuf],
            [4, this.cbRestMassHBuf],
            [5, this.bodyContactBuf],
            [6, this.gradBuf],
            [7, this.cbHdiagBuf],
            [8, this.rmsPartialBuf],
        ]);

        // 1-ring symmetric graph low-pass smoother bind groups (disp -> tmp -> disp)
        this.bgCbSmooth1 = mkBG(cbPipes.pSmoothVec3, [
            [0, this.uniformBuf],
            [1, this.cbParamsBuf],
            [2, this.displacementBuf],
            [3, this.graphRowPtrBuf],
            [4, this.graphSrcBuf],
            [5, this.cbSmoothTmpBuf],
        ]);
        this.bgCbSmooth2 = mkBG(cbPipes.pSmoothVec3, [
            [0, this.uniformBuf],
            [1, this.cbParamsBuf],
            [2, this.cbSmoothTmpBuf],
            [3, this.graphRowPtrBuf],
            [4, this.graphSrcBuf],
            [5, this.displacementBuf],
        ]);

        // L-BFGS bind groups
        this.bgCbApplyIter0 = mkBG(cbPipes.pApplyIter0, [
            [0, this.uniformBuf],
            [1, this.cbParamsBuf],
            [2, this.scalarsBuf],
            [3, this.candidateBuf],
            [4, this.gradBuf],
            [5, this.cbHdiagBuf],
            [6, this.cbVecsBuf],
            [7, this.cbStateBuf],
            [8, this.displacementBuf],
            [9, this.fractionsBuf],
        ]);
        this.bgCbReduceSlots = this.cbParamsBufs.map((pBuf) =>
            mkBG(cbPipes.pReduce, [
                [0, this.uniformBuf],
                [1, pBuf],
                [2, this.candidateBuf],
                [3, this.gradBuf],
                [4, this.cbHdiagBuf],
                [5, this.cbVecsBuf],
                [6, this.cbStateBuf],
                [7, this.cbPartialsBuf],
            ])
        );
        this.bgCbFinishSolve = mkBG(cbPipes.pFinishSolve, [
            [0, this.cbParamsBuf],
            [1, this.cbPartialsBuf],
            [2, this.cbStateBuf],
        ]);
        this.bgCbApply = mkBG(cbPipes.pApplyDatInit, [
            [0, this.uniformBuf],
            [1, this.cbParamsBuf],
            [2, this.scalarsBuf],
            [3, this.candidateBuf],
            [4, this.gradBuf],
            [5, this.cbHdiagBuf],
            [6, this.cbVecsBuf],
            [7, this.cbStateBuf],
            [8, this.displacementBuf],
            [9, this.fractionsBuf],
        ]);

        this._uploadStaticH();
    }

    _uploadStaticH() {
        if (!this.cbRestMassHBuf) return;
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

            // Triangles: exact isotropic membrane stretch + area diagonal Hessian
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
            // Hinges: isotropic bending stiffness floor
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
        this.device.queue.writeBuffer(this.cbRestMassHBuf, 0, out);
    }

    uploadUniforms() {
        super.uploadUniforms();
        this._uploadStaticH();
    }

    setEngine(mode) {
        if (mode !== "cblbfgs" && mode !== "nedo") {
            throw new Error(`Unknown engine mode: ${mode}`);
        }
        this.engine = mode;
        globalThis.__FAST_CLOTH_DEFAULT_ENGINE = mode;
    }

    encodeGradient(pass) {
        if (this.engine === "cblbfgs" && this.cbPipes) {
            const cb = this.cbPipes;
            const ind = this.indirectBuf;
            if (this.isShell) {
                // Cloth/shell: NeDO membrane+hinge elasticity -> lock-free VT/EE grad+H -> gather -> vertex+body
                pass.setPipeline(this.pipelines.pElasticity);
                pass.setBindGroup(0, this.bgElasticity);
                pass.dispatchWorkgroups(this.wgElastic64);
            } else {
                // Tet: fused Stable Neo-Hookean grad + volumetric rank-1 SPD Hessian
                pass.setPipeline(cb.pTetGradHdiag);
                pass.setBindGroup(0, this.bgCbTetGH);
                pass.dispatchWorkgroups(this.wgTets64);
            }

            pass.setPipeline(cb.pContactVTGradHdiag);
            pass.setBindGroup(0, this.bgCbContactVTGH);
            pass.dispatchWorkgroupsIndirect(ind, 0);

            pass.setPipeline(cb.pContactEEGradHdiag);
            pass.setBindGroup(0, this.bgCbContactEEGH);
            pass.dispatchWorkgroupsIndirect(ind, 16);

            if (this.isShell) {
                pass.setPipeline(cb.pGatherShellGradHdiag);
                pass.setBindGroup(0, this.bgCbGatherShellGH);
                pass.dispatchWorkgroups(this.wgVerts32);
            } else {
                pass.setPipeline(cb.pGatherGradHdiag);
                pass.setBindGroup(0, this.bgCbGatherGH);
                pass.dispatchWorkgroups(this.wgVerts32);
            }

            pass.setPipeline(cb.pVertexEnergyHdiag);
            pass.setBindGroup(0, this.bgCbVertexEnergyH);
            pass.dispatchWorkgroups(this.wgVerts64);
        } else {
            super.encodeGradient(pass);
        }
    }

    encodeOneCblbfgsIteration(pass) {
        const cb = this.cbPipes;
        const np = this.pipelines;
        const ind = this.indirectBuf;

        // 1. Compact L-BFGS (M = 6): iter-0 specialized fast path skips reduce + 6x6 solve!
        if (this.iterIndex === 0) {
            pass.setPipeline(cb.pApplyIter0);
            pass.setBindGroup(0, this.bgCbApplyIter0);
            pass.dispatchWorkgroups(this.wgVerts64);
        } else {
            const maxSlots = Math.min(this.iterIndex - 1, 6);
            pass.setPipeline(cb.pReduce);
            pass.setBindGroup(0, this.bgCbReduceSlots[maxSlots]);
            pass.dispatchWorkgroups(this.wgVerts64);

            pass.setPipeline(cb.pFinishSolve);
            pass.setBindGroup(0, this.bgCbFinishSolve);
            pass.dispatchWorkgroups(1);

            pass.setPipeline(cb.pApplyDatInit);
            pass.setBindGroup(0, this.bgCbApply);
            pass.dispatchWorkgroups(this.wgVerts64);
        }

        // 2. For volumetric tets at low iteration budgets (iter < 5), apply a 2-pass
        //    degree-normalized 1-ring symmetric graph low-pass filter to propagate
        //    impact impulses cleanly and crush high-frequency contact jitter.
        if (!this.isShell && this.iterIndex < 5) {
            pass.setPipeline(cb.pSmoothVec3);
            pass.setBindGroup(0, this.bgCbSmooth1);
            pass.dispatchWorkgroups(this.wgVerts64);

            pass.setPipeline(cb.pSmoothVec3);
            pass.setBindGroup(0, this.bgCbSmooth2);
            pass.dispatchWorkgroups(this.wgVerts64);
        }

        // 3. Exact shared NeDO DAT truncation & commit
        pass.setPipeline(np.pDatTruncVT);
        pass.setBindGroup(0, this.bgDatPlanarVTFromCand);
        pass.dispatchWorkgroupsIndirect(ind, 0);

        pass.setPipeline(np.pDatTruncEE);
        pass.setBindGroup(0, this.bgDatPlanarEEFromCand);
        pass.dispatchWorkgroupsIndirect(ind, 16);

        pass.setPipeline(np.pCommitIteration);
        pass.setBindGroup(0, this.bgDatIter);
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
        this.engine = mode;
        this.params.iterations = iters;
        this.uploadUniforms();

        // Warmup
        this.reset();
        for (let s = 0; s < warmup; ) {
            const b = Math.min(batchSize, warmup - s);
            this.advanceSteps(b * iters, b, false);
            s += b;
        }
        await this.device.queue.onSubmittedWorkDone();

        // Timed run
        this.reset();
        await this.device.queue.onSubmittedWorkDone();
        const t0 = performance.now();
        for (let s = 0; s < nSteps; ) {
            const b = Math.min(batchSize, nSteps - s);
            const lastBatch = s + b >= nSteps;
            this.advanceSteps(b * iters, b, lastBatch);
            s += b;
        }
        await this.device.queue.onSubmittedWorkDone();
        const elapsedMs = performance.now() - t0;

        while (this.readbackPending) {
            await new Promise((r) => setTimeout(r, 1));
        }

        const diag = { ...this.latestDiag };
        const msPerSub = elapsedMs / nSteps;
        const renderFps = (nSteps / 10.0) / (elapsedMs / 1000.0);

        this.engine = prevEngine;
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
            vtOverflow: diag.vtOverflow,
            eeOverflow: diag.eeOverflow,
        };
    }
}

export { DEFAULT_SIM_PARAMS, DualEngineSolver as NedoSolver };
