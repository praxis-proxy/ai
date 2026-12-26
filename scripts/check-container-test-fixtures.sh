#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Praxis Contributors

# Compile-time test fixtures must survive the production image's ignore rules.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
engine=${CONTAINER_ENGINE:-docker}
work=$(mktemp -d)
local_configs=()
trap 'rm -rf -- "$work"; rm -f -- "${local_configs[@]}"' EXIT
fixture_paths=(examples/configs docs/conformance/specs/openai-openapi.yaml)
if ! git -C "$root" diff --cached --quiet HEAD -- "${fixture_paths[@]}" ||
   ! git -C "$root" diff --quiet -- "${fixture_paths[@]}"; then
  echo 'Commit fixture edits before qualification; keep real credentials outside tracked examples.' >&2
  exit 1
fi
python3 "$root/scripts/sync-container-test-fixtures.py"
# Compare the exported context with committed fixtures and prove unrelated local
# YAML files are excluded in every directory. Check discovery before consuming it.
git -C "$root" ls-files -z -- examples/configs > "$work/fixtures.zlist"
while IFS= read -r -d '' fixture; do
  mkdir -p "$work/expected/$(dirname -- "$fixture")"
  cp -- "$root/$fixture" "$work/expected/$fixture"
done < "$work/fixtures.zlist"
find "$work/expected/examples/configs" -type d -print0 > "$work/directories.zlist"
while IFS= read -r -d '' directory; do
  local_configs+=("$(mktemp "$root/${directory#"$work/expected/"}/local-config-XXXXXXXX.yaml")")
done < "$work/directories.zlist"
cat > "$work/Containerfile" <<'EOF'
FROM scratch
COPY examples/configs /examples/configs
COPY docs/conformance/specs/openai-openapi.yaml /docs/conformance/specs/openai-openapi.yaml
EOF
"$engine" build --quiet --file "$work/Containerfile" \
  --output "type=local,dest=$work/context" "$root"
diff --recursive --brief \
  "$work/expected/examples/configs" "$work/context/examples/configs"
cmp "$root/docs/conformance/specs/openai-openapi.yaml" \
  "$work/context/docs/conformance/specs/openai-openapi.yaml"
echo 'All example configurations and the OpenAI test schema survive the container build context'
