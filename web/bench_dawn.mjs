#!/usr/bin/env node
// =========================================================================
// Headless Native WebGPU (Google Dawn / Vulkan) Benchmark:
// Compares fast-cloth-solver L-BFGS (WGSL) vs. NeDO GNN (WGSL) on the
// exact published squishy-ball demo mesh (ball_2k.nedo, 2,068 verts, 5,863 tets).
// =========================================================================

import fs from "node:fs";
import zlib from "node:zlib";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
// Resolve `webgpu` (Google Dawn) either locally in web/node_modules or /tmp/dawn_test
let webgpuMod;
for (const cand of ["webgpu", "/tmp/dawn_test/node_modules/webgpu"]) {
    try {
        webgpuMod = require(cand);
        break;
    } catch {}
}
if (!webgpuMod) {
    console.error("Missing 'webgpu' (Google Dawn) package. Install via: cd web && npm install webgpu");
    process.exit(1);
}
Object.assign(globalThis, webgpuMod.globals);

// Minimal local file fetch shim for vendor/ assets in Node
const vendorDir = new URL("./vendor/", import.meta.url);
globalThis.fetch = async (url) => {
    const p = typeof url === "string" ? new URL(url, import.meta.url) : url;
    const buf = fs.readFileSync(p);
    return {
        ok: true,
        status: 200,
        arrayBuffer: async () => buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength),
    };
};

// Parse gzipped .nedo mesh & .nedw weights cleanly in Node
function readGunzip(fileUrl) {
    const raw = fs.readFileSync(fileUrl);
    const buf = raw[0] === 0x1f && raw[1] === 0x8b ? zlib.gunzipSync(raw) : raw;
    return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
}

const { buildBallMesh } = await import("./vendor/nedo_runtime.js");
const { DualEngineSolver } = await import("./engine_bridge.js");

function parseMeshLocal(fileUrl) {
    const ab = readGunzip(fileUrl);
    const dv = new DataView(ab);
    const vCnt = dv.getUint32(8, true);
    const tCnt = dv.getUint32(12, true);
    return {
        vertexCount: vCnt,
        tetCount: tCnt,
        restPositions: new Float32Array(ab, 16, vCnt * 3),
        tets: new Uint32Array(ab, 16 + vCnt * 12, tCnt * 4),
    };
}

function parseWeightsLocal(fileUrl) {
    const ab = readGunzip(fileUrl);
    const dv = new DataView(ab);
    const ver = dv.getUint32(4, true);
    const pCnt = dv.getUint32(8, true);
    const contactScale = dv.getFloat32(12, true);
    const initialScale = dv.getFloat32(16, true);
    const isF16 = ver === 2;
    return {
        paramCount: pCnt,
        contactScale,
        initialScale,
        weights: isF16 ? new Uint16Array(ab, 20, pCnt) : new Float32Array(ab, 20, pCnt),
        isF16,
    };
}

async function main() {
    // Enable skip_validation on native Dawn for true GPU compute throughput
    // (default dawn.node runs heavy CPU-side WebGPU validation on every dispatch).
    const gpu = webgpuMod.create(["enable-dawn-features=skip_validation"]);
    const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("No Dawn WebGPU adapter found");
    const useF16 = adapter.features.has("shader-f16");
    const device = await adapter.requestDevice({
        requiredFeatures: useF16 ? ["shader-f16"] : [],
    });
    device.addEventListener("uncapturederror", (ev) => {
        console.error("[Dawn WebGPU Error]", ev.error?.message || ev.error);
        process.exit(1);
    });

    console.log(
        `Dawn WebGPU Adapter: ${adapter.info.vendor} / ${adapter.info.device} (${adapter.info.architecture}), shader-f16=${useF16}`
    );

    const meshRaw = parseMeshLocal(new URL("ball_2k.nedo", vendorDir));
    const mesh = buildBallMesh(meshRaw);
    const weightsFile = useF16 ? "weights_9d_f16.nedo" : "weights_9d.nedo";
    const weights = parseWeightsLocal(new URL(weightsFile, vendorDir));

    const solver = await DualEngineSolver.create(device, mesh, weights, {
        youngModulus: 100000,
        poissonRatio: 0.4,
        density: 1000,
        friction: 0.6,
        damping: "low",
        iterations: 5,
    });

    const nSteps = 600; // 2.0 s rollout (matches squishy-ball benchmark!)
    const warmup = 15;
    const itersList = [5, 10, 20, 30];

    console.log(`\nMesh: ball_2k.nedo (${mesh.vertexCount} verts, ${mesh.tetCount} tets) | ${nSteps} substeps (2.0 s, dt=1/300)`);
    console.log("----------------------------------------------------------------------------------------------------");
    console.log("Engine            |  K | RT factor |  ms/substep |  Grad RMS  | InvTets |  VT / EE   | Speedup");
    console.log("----------------------------------------------------------------------------------------------------");

    for (const K of itersList) {
        const resNedo = await solver.benchmarkEngine("nedo", nSteps, warmup, K, 10);
        const resOurs = await solver.benchmarkEngine("cblbfgs", nSteps, warmup, K, 10);
        const spd = resOurs.realTimeFactor / resNedo.realTimeFactor;
        console.log(
            `${"NeDO (GNN)".padEnd(17)} | ${String(K).padStart(2)} | ${(resNedo.realTimeFactor.toFixed(2) + "x").padStart(9)} | ${resNedo.msPerSub.toFixed(3).padStart(11)} | ${resNedo.gradRms.toExponential(2).padStart(10)} | ${String(resNedo.invertedTets).padStart(7)} | ${String(resNedo.vtPairs).padStart(4)}/${String(resNedo.eePairs).padEnd(5)} | 1.00x`
        );
        console.log(
            `${"L-BFGS (Ours)".padEnd(17)} | ${String(K).padStart(2)} | ${(resOurs.realTimeFactor.toFixed(2) + "x").padStart(9)} | ${resOurs.msPerSub.toFixed(3).padStart(11)} | ${resOurs.gradRms.toExponential(2).padStart(10)} | ${String(resOurs.invertedTets).padStart(7)} | ${String(resOurs.vtPairs).padStart(4)}/${String(resOurs.eePairs).padEnd(5)} | ${spd.toFixed(2)}x`
        );
    }
    console.log("----------------------------------------------------------------------------------------------------");
    solver.destroy();
    device.destroy();
}

main().catch((err) => {
    console.error(err);
    process.exit(1);
});
