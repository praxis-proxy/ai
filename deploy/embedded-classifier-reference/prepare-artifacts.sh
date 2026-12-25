#!/usr/bin/env bash
# Run only in the disposable build container described in README.md.
set -euo pipefail
[[ -e /.dockerenv || -e /run/.containerenv ]] || { echo "Run inside a disposable container" >&2; exit 1; }
source_dir=${1:?source checkout required}
output_dir=${2:?empty artifact directory required}
revision=288a7b9c6c533b9842de62a6312fac49b3c3a83f
[[ ! -e "$output_dir/praxis-ai" ]] || { echo "Use a fresh artifact directory" >&2; exit 1; }
apt-get update
apt-get install -y --no-install-recommends protobuf-compiler python3 python3-venv pkg-config libssl-dev clang make
python3 -m venv /tmp/reference-tools
/tmp/reference-tools/bin/pip install cmake==3.31.6
export PATH=/tmp/reference-tools/bin:$PATH
build_dir=$(mktemp -d /tmp/embedded-build.XXXXXX)
git -c safe.directory="$source_dir" -C "$source_dir" archive "$revision" | tar -x -C "$build_dir"
cd "$build_dir"
export CARGO_BUILD_JOBS=4 RAYON_NUM_THREADS=1 OPENSSL_NO_VENDOR=1
cargo build --locked -p praxis-ai-proxy --release --no-default-features --features llmd-semantic-classifier
mkdir -p "$output_dir"
cp target/release/praxis-ai "$output_dir/praxis-ai"
python3 scripts/fetch-classifier-model.py "$output_dir/model"
cp tests/fixtures/embedded-classifier/model.json "$output_dir/model-manifest.json"
cp Cargo.lock "$output_dir/Cargo.lock"
printf '%s\n' "$revision" > "$output_dir/SOURCE_REVISION"
cd "$output_dir"
sha256sum praxis-ai Cargo.lock SOURCE_REVISION model-manifest.json model/* > SHA256SUMS
chmod a+rx praxis-ai
