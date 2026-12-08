#!/usr/bin/env bash
# Deploy fast-cloth-solver/web/ (including fetched vendor/ assets) to the orphan `gh-pages` branch.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WEB_DIR="${REPO_ROOT}/web"

if [[ ! -f "${WEB_DIR}/vendor/ball_2k.nedo" || ! -f "${WEB_DIR}/vendor/nedo_runtime.js" || ! -f "${WEB_DIR}/vendor/manipulation_8k.nedo" ]]; then
    "${WEB_DIR}/fetch_nedo_assets.sh"
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

cp -R "${WEB_DIR}/." "${TMP_DIR}/"
rm -rf "${TMP_DIR}/experiments" "${TMP_DIR}/node_modules" "${TMP_DIR}/bench_dawn.mjs" "${TMP_DIR}/fetch_nedo_assets.sh" "${TMP_DIR}/deploy_pages.sh" "${TMP_DIR}/subdivide_shirt.py"
touch "${TMP_DIR}/.nojekyll"

REMOTE_URL="$(git -C "${REPO_ROOT}" remote get-url origin)"
(
    cd "${TMP_DIR}"
    git init -q -b gh-pages
    git add -A
    git commit -q -m "Deploy WebGPU dual-engine squishy-ball demo to GitHub Pages"
    git remote add origin "${REMOTE_URL}"
    git push -f origin gh-pages
)

echo "Deployed web demo to branch gh-pages (${REMOTE_URL})."
