#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Praxis Contributors

# Freeze both references to image IDs before comparing their executables.
set -euo pipefail
engine=${CONTAINER_ENGINE:-podman}
report_image=$("$engine" image inspect --format '{{.Id}}' "${1:?report image required}")
runtime_image=$("$engine" image inspect --format '{{.Id}}' "${2:?runtime image required}")
printf 'report image: %s\nruntime image: %s\n' "$report_image" "$runtime_image"
report_sum=$("$engine" run --rm --entrypoint sha256sum "$report_image" /fips/praxis-ai)
runtime_sum=$("$engine" run --rm --entrypoint sha256sum "$runtime_image" /usr/local/bin/praxis-ai)
printf 'report binary: %s\nruntime binary: %s\n' "$report_sum" "$runtime_sum"
report_digest=${report_sum%% *}
runtime_digest=${runtime_sum%% *}
if [[ ! $report_digest =~ ^[0-9a-f]{64}$ || ! $runtime_digest =~ ^[0-9a-f]{64}$ ]]; then
  echo 'Cannot compare image binaries: invalid SHA-256 output' >&2
  exit 1
fi
if [[ $report_digest != "$runtime_digest" ]]; then
  echo 'Report and runtime binaries differ; repeat qualification for the intended runtime' >&2
  exit 1
fi
echo 'Report and runtime binary SHA-256 values match'
