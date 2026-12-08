#!/usr/bin/env bash
set -euo pipefail

# Fetches the published NeDO squishy-ball WebGPU demo assets (~750 KB total)
# from https://zhoujingyu.com/nedo/ into web/vendor/ so our side-by-side
# L-BFGS vs. NeDO WebGPU demo can run locally with an engine toggle.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="$SCRIPT_DIR/vendor"
mkdir -p "$OUT"

BASE="https://zhoujingyu.com"

echo "Fetching NeDO 3-scene meshes, weights, and WebGPU demo runtime into $OUT..."
curl -fsSL "$BASE/_astro/ball_2k.DQdM6wzc.nedo" -o "$OUT/ball_2k.nedo"
curl -fsSL "$BASE/_astro/manipulation_2k.BRrYogZQ.nedo" -o "$OUT/manipulation_2k.nedo"
curl -fsSL "$BASE/_astro/manipulation_3k.3NDpo2Gh.nedo" -o "$OUT/manipulation_3k.nedo"
curl -fsSL "$BASE/_astro/manipulation_4k.DI65Zr_z.nedo" -o "$OUT/manipulation_4k.nedo"
curl -fsSL "$BASE/_astro/weights_9d.CqYBvygX.nedo" -o "$OUT/weights_9d.nedo"
curl -fsSL "$BASE/_astro/weights_9d_f16.Ci-2VXOA.nedo" -o "$OUT/weights_9d_f16.nedo"
curl -fsSL "$BASE/_astro/SimulationExamples.astro_astro_type_script_index_0_lang.BwoOoxvj.js" -o "$OUT/nedo_runtime.js"
curl -fsSL "$BASE/_astro/solver.MN0bWkCB.js" -o "$OUT/nedo_solver.js"
curl -fsSL "$BASE/_astro/BaseHead.BIW17Hfk.css" -o "$OUT/nedo_base.css"
curl -fsSL "$BASE/_astro/_slug_.y8zEClr9.css" -o "$OUT/nedo_demo.css"

# Wire minimal local ES-module bridge:
# 1. nedo_runtime.js -> imports ../engine_bridge.js (DualEngineSolver) instead of ./solver.*.js,
#    guards top-level DOM auto-mount for headless Dawn/Node use, and exports mesh/weight helpers.
# 2. nedo_solver.js  -> imports ./nedo_runtime.js instead of ./SimulationExamples.*.js.
python3 - "$OUT" << 'PY'
import sys, pathlib
out = pathlib.Path(sys.argv[1])

rt_path = out / "nedo_runtime.js"
rt = rt_path.read_text()
rt = rt.replace("import(`./solver.MN0bWkCB.js`)", "import(`../engine_bridge.js`)")
rt = rt.replace(
    "for(let e of document.querySelectorAll(`[data-simulation-examples]`)){",
    "if(typeof document<`u`)for(let e of document.querySelectorAll(`[data-simulation-examples]`)){",
)
old_exp = "export{m as a,h as c,t as d,p as i,a as l,ie as n,f as o,D as r,b as s,Oe as t,i as u};"
new_exp = "export{m as a,h as c,t as d,p as i,a as l,ie as n,f as o,D as r,b as s,Oe as t,i as u,O as buildBallMesh,A as buildClothMesh,j as loadManipulationAsset,s as loadMeshAsset,c as loadWeightsAsset,Je as mountNedoDemo};"
assert old_exp in rt, "Unexpected export signature in nedo_runtime.js"
rt = rt.replace(old_exp, new_exp)
rt_path.write_text(rt)

sv_path = out / "nedo_solver.js"
sv = sv_path.read_text()
sv = sv.replace(
    "./SimulationExamples.astro_astro_type_script_index_0_lang.BwoOoxvj.js",
    "./nedo_runtime.js",
)
sv_path.write_text(sv)
print("Patched module links cleanly.")
PY

# 8K shirt (not published by NeDO): 1-to-4 midpoint subdivision of the 2K shirt.
python3 "$SCRIPT_DIR/subdivide_shirt.py" "$OUT/manipulation_2k.nedo" "$OUT/manipulation_8k.nedo"

ls -lh "$OUT"
