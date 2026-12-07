#!/usr/bin/env bash
set -euo pipefail

DEST="${1:-data/nedo-examples}"
URL="https://www.dropbox.com/scl/fo/j3puihucujjhusfx2c032/AGu0QpQhrjpCZPbdRH5TAwk?rlkey=v2drpf47bvf4g9t86a9f67jxh&st=k2y2y1oq&dl=1"

mkdir -p "$(dirname "$DEST")"
TMP_ZIP="$(dirname "$DEST")/nedo-examples.zip"

echo "Downloading upstream NeDO example scenes (~295 MB)..."
curl -fL --progress-bar "$URL" -o "$TMP_ZIP"

echo "Extracting into $DEST..."
mkdir -p "$DEST"
unzip -q -o "$TMP_ZIP" -d "$DEST"
# Handle nested zip if Dropbox wraps nedo-examples.zip inside the folder archive
if [ -f "$DEST/nedo-examples.zip" ]; then
    unzip -q -o "$DEST/nedo-examples.zip" -d "$DEST"
    rm -f "$DEST/nedo-examples.zip"
fi
rm -f "$TMP_ZIP"
echo "Done! Run: ./bench all --data $DEST"
