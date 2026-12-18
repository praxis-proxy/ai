#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Praxis Contributors

# Disposable NeMo Guardrails server for the live ai_guardrails contract tests.
# The rails in ./configs need no LLM, API key, or GPU.
set -euo pipefail

# The pin is the minimum NeMo release the docs require. NEMO_VERSION=latest
# resolves the newest release and its current dependencies (weekly drift run).
NEMO_VERSION=${NEMO_VERSION:-0.24.0}
# Freeze transitive dependencies for pinned runs so the lane stays reproducible.
NEMO_EXCLUDE_NEWER=${NEMO_EXCLUDE_NEWER:-2026-12-01T00:00:00Z}
# Presidio hardcodes this spaCy model for sensitive data detection.
SPACY_MODEL="en_core_web_lg @ https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl#sha256=293e9547a655b25499198ab15a525b05b9407a75f10255e405e8c3854329ab63"

command -v uv >/dev/null || {
  echo "uv is required to launch NeMo Guardrails" >&2
  exit 2
}

uv_args=(tool run --isolated --python 3.12 --with "$SPACY_MODEL")
if [[ "$NEMO_VERSION" == latest ]]; then
  uv_args+=(--from "nemoguardrails[sdd,server]")
else
  [[ "$NEMO_VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || {
    echo "NEMO_VERSION must be latest or an exact release, got '$NEMO_VERSION'" >&2
    exit 2
  }
  uv_args+=(--exclude-newer "$NEMO_EXCLUDE_NEWER" --from "nemoguardrails[sdd,server]==$NEMO_VERSION")
fi

fixture_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
port=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
log=$(mktemp "${TMPDIR:-/tmp}/praxis-nemo.XXXXXX")
server_pid=
cleanup() {
  status=$?
  if [[ -n "$server_pid" ]]; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
  if (( status != 0 )); then
    cat "$log" >&2 || true
  fi
  rm -f "$log" "$log.cargo"
}
trap cleanup EXIT

# Resolve and download before starting the readiness clock.
uv "${uv_args[@]}" nemoguardrails --version

# `pii` is the default configuration, so checks without config_ids use it.
uv "${uv_args[@]}" nemoguardrails server \
  --port "$port" \
  --config "$fixture_dir/configs" \
  --default-config-id pii \
  --disable-chat-ui >"$log" 2>&1 &
server_pid=$!

ready=false
for _attempt in {1..120}; do
  if curl --fail --silent --max-time 2 "http://127.0.0.1:$port/v1/rails/configs" >/dev/null 2>&1; then
    ready=true
    break
  fi
  kill -0 "$server_pid" 2>/dev/null || break
  sleep 1
done
if [[ "$ready" != true ]]; then
  echo "NeMo Guardrails did not become ready on port $port" >&2
  exit 1
fi

export PRAXIS_TEST_NEMO_PORT=$port
# Fail instead of skipping if the tests cannot find the server.
export PRAXIS_TEST_NEMO_REQUIRE_LIVE=1

test_args=()
if [[ -n "${V:-}" ]]; then
  test_args+=(--nocapture)
fi
status=0
cargo test -p praxis-tests-integration --test suite -- \
  examples::guardrails_nemo_live:: "${test_args[@]}" 2>&1 | tee "$log.cargo" || status=$?
# Tie the result to this run's server: if it exited (for example, it lost the
# port to another listener), the tests may have reached a different server.
if ! kill -0 "$server_pid" 2>/dev/null; then
  echo "NeMo Guardrails (pid $server_pid) exited during the run; results do not reflect NEMO_VERSION=$NEMO_VERSION" >&2
  status=1
fi
# A renamed module matches nothing and reports success; require real runs.
if (( status == 0 )) && ! grep -Eq '^test result: ok\. [1-9][0-9]* passed' "$log.cargo"; then
  echo "no live NeMo tests ran; update the module filter in $0" >&2
  status=1
fi
exit "$status"
