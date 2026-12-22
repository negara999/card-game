#!/bin/bash
# Deploy the card-reader function to a local CVAT / Nuclio install.
#
# Prerequisites (see the CVAT "Installation Auto Annotation" docs):
#   - CVAT started with the serverless compose overlay
#   - nuctl 1.13.0 matching the version in docker-compose.serverless.yml
#
# The 12 MB model is copied next to the function because Nuclio build contexts
# only see the function directory.
set -eu

HERE="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
SRC="$HERE/../../models/cards_riffle.onnx"
DST="$HERE/model/cards_riffle.onnx"

mkdir -p "$HERE/model"
if [ ! -f "$DST" ]; then
  cp "$SRC" "$DST"
  echo "copied $(basename "$SRC") -> model/"
fi

nuctl create project cvat --platform local || true

nuctl deploy --project-name cvat \
  --path "$HERE" \
  --file "$HERE/function.yaml" \
  --platform local \
  --env CVAT_FUNCTIONS_REDIS_HOST=cvat_redis_ondisk \
  --env CVAT_FUNCTIONS_REDIS_PORT=6666 \
  --platform-config '{"attributes": {"network": "cvat_cvat"}}'

nuctl get function --platform local