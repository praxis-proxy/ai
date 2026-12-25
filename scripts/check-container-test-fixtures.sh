#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Praxis Contributors

# Compile-time test fixtures must survive the production image's ignore rules.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
engine=${CONTAINER_ENGINE:-docker}
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cat > "$work/Containerfile" <<'EOF'
FROM scratch
COPY examples/configs /examples/configs
COPY docs/conformance/specs/openai-openapi.yaml /docs/conformance/specs/openai-openapi.yaml
EOF
"$engine" build --quiet --file "$work/Containerfile" \
  --output "type=local,dest=$work/context" "$root"
diff --recursive --brief --exclude='*.md' \
  "$root/examples/configs" "$work/context/examples/configs"
cmp "$root/docs/conformance/specs/openai-openapi.yaml" \
  "$work/context/docs/conformance/specs/openai-openapi.yaml"
echo 'All example configurations and the OpenAI test schema survive the container build context'
