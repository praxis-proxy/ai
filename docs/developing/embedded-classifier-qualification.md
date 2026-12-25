# Qualify a classifier-enabled gateway build

For the gateway owner completing [#2622](https://github.com/praxis-proxy/ai/issues/2622).
Build and assess one immutable gateway image, then hand that same image and its
receipts to the deployment owner. ModelCar publication, mounting and installed
readiness belong to [#2567](https://github.com/praxis-proxy/ai/issues/2567).

## Select and record the inputs

Use a clean checkout of a named source revision and committed lockfile. Keep real
credentials outside tracked example files: the builder receives those fixtures,
even though the runtime image does not copy them. For local changes,
retain the source archive and patch as well; a base revision alone cannot
identify modified source. Record:

- Gateway revision, source/lockfile checksums, compiler, target architecture and
  the complete Cargo feature selection, with defaults disabled.
- Classifier library revision from `Cargo.lock` and the verified ModelCar
  content digest and model/tokenizer/taxonomy revisions. The deployment owner
  records the separately published ModelCar OCI digest.
- Pinned builder/runtime base-image digests and signature-verification results.

Keep the same feature selection, image reference and receipt directory for
every command. For the embedded-producer profile:

```console
export QUALIFICATION_RUN=$(date -u +%Y%m%d%H%M%S)-$$
export FIPS_FEATURES=aws-sigv4-filter,llmd-semantic-classifier
export IMAGE=localhost/praxis-ai-embedded-qualification-$QUALIFICATION_RUN
export FIPS_CHECK_IMAGE=localhost/praxis-ai-embedded-qualification-report-$QUALIFICATION_RUN
export FIPS_TOOLCHAIN_IMAGE=localhost/praxis-ai-embedded-toolchain-$QUALIFICATION_RUN
export FIPS_TARGET_DIR=target/embedded-qualification-$QUALIFICATION_RUN
```

Before recording inputs, run:

```console
CONTAINER_ENGINE=podman bash scripts/check-container-test-fixtures.sh
```

This rejects staged or unstaged fixture edits without printing their contents,
checks the tracked allowlist and verifies the exported context.

Retain a snapshot of the exact source used to build the image, together with its
checksum and the lockfile checksum. For a clean, committed candidate:

```console
mkdir -p "$FIPS_TARGET_DIR"
git archive --format=tar --output="$FIPS_TARGET_DIR/source.tar" HEAD
(cd "$FIPS_TARGET_DIR" && sha256sum source.tar > source.tar.sha256)
sha256sum Cargo.lock > "$FIPS_TARGET_DIR/Cargo.lock.sha256"
```

For a modified checkout, snapshot the actual modified tree, including recorded
patches and untracked build inputs, before computing these checksums. An archive
of `HEAD` alone does not identify uncommitted changes.

These are qualification overrides. The published FIPS profile stays unchanged.
Use the server-free classifier dependency and lockfile from
[#2658](https://github.com/praxis-proxy/ai/pull/2658), which implements
[#2632](https://github.com/praxis-proxy/ai/issues/2632). Record the adopted commit;
if testing before merge, identify the exact prerequisite PR head as well.
Do not install `protoc` to bypass a build failure. The intended dependency
disables upstream defaults and selects Candle without the classifier server,
protobuf generation or ONNX Runtime. Recheck this on the final lockfile:

```console
cargo tree --locked -p praxis-ai-proxy --no-default-features \
  --features "$FIPS_FEATURES" --edges normal,build --format '{p} [{f}]'
```

Retain the classifier subtree and the dependency-policy/audit results. Other
gateway components can legitimately use transport crates; assess their paths
rather than treating a crate's presence anywhere as a classifier server leak.

Reserve these references exclusively for this run through scan, save, target
verification and handoff. Do not rebuild or retag them while collecting receipts.
After the image build, record `make -s fips-image-ref` and its
`podman image inspect --format '{{.Id}}' <reference>` result. Verify that identity
before subsequent image checks and archive save, and after loading on the target.
If it changes, start a new run with new references and repeat the image checks;
do not combine receipts from the two images. On resume, restore the recorded
settings rather than generating another run identifier.

## Build and assess

Use the existing [FIPS tools](fips.md) and preserve each command's output and
exit status, including failures:

```console
make fips-deps
make fips-signature-store
make fips-verify-image
make fips-check
make container-fips
make fips-image-compare
make fips-smoke
make fips-scanner fips-oc
make fips-scan
make fips-image-save
```

`fips-image-compare` resolves the report and runtime references to image IDs,
compares their executable SHA-256 values and retains the result in
`$FIPS_TARGET_DIR/image-binary-comparison.txt`. The report also prints its binary
digest. A mismatch blocks handoff: rebuild and reassess the intended runtime,
then repeat the comparison. Repeat it if either reference changes.

Do not proceed past a failed gate without recording it. `fips-deps` assesses
the selected normal/build graph and source guards; it does not build or qualify
a runtime image. `fips-check` builds on UBI with Red Hat's toolchain, runs the
provider tests and assesses the resulting binary. `fips-scan` checks the runtime
image. A native dependency-policy/audit pass is separate from these checks.

An earlier default-image scan or probe does not qualify this classifier-enabled
image. Keep its source, lockfile, selected features, image identity and check
results together. If strict module attestation fails, retain the finding and
record the release/FIPS owner's disposition; do not weaken the check or infer
the container module's status from the host module's status.

Run the existing [embedded producer checks](../guides/embedded-classifier.md)
against the same source and compatible pinned artifact. Also run the ignored
real-model integration check explicitly from the repository root, using an
absolute path to the verified fixture:

```console
export EMBEDDED_CLASSIFIER_MODEL_DIR="$PWD/target/classifier-model"
RAYON_NUM_THREADS=1 cargo test --locked -p praxis-tests-integration \
  --no-default-features --features "$FIPS_FEATURES" \
  embedded_classifier_example -- --ignored --nocapture
```

Together these checks cover real inference, warmup/reload recovery, bypass,
policy and representative degradation. Record the integration check's output
and exit status separately from the image/FIPS results; the host suite skips
this ignored test.

## Verify on a FIPS-enabled target

A non-FIPS workstation can collect structural and build evidence, but cannot
complete this step. Copy the saved run directory, including the source snapshot,
checksums, image archive and identity file, to the FIPS-enabled RHEL target.
Restore the recorded exported settings; do not generate a new run identifier.

Restore the source snapshot recorded for the build into a fresh directory and
verify its archive and lockfile checksums before running any target commands:

```console
export FIPS_TARGET_DIR=$(cd "$FIPS_TARGET_DIR" && pwd)
(cd "$FIPS_TARGET_DIR" && sha256sum --check source.tar.sha256)
mkdir "$FIPS_TARGET_DIR/source"
tar --extract --file "$FIPS_TARGET_DIR/source.tar" --directory "$FIPS_TARGET_DIR/source"
cd "$FIPS_TARGET_DIR/source"
sha256sum --check "$FIPS_TARGET_DIR/Cargo.lock.sha256"
```

The snapshot must include any recorded local patches. Stop on a checksum
mismatch. Run the following commands from that restored source root:
`test-fips-host` mounts this checkout, so the target's pre-existing checkout
cannot substitute for the image's build source. Keep the restored files unchanged
while collecting evidence.

```console
make fips-image-load
make fips-host-check FIPS_HOST_CHECK_ARGS=--require-certified
make fips-toolchain
make test-fips-host
make fips-runtime-probe
```

Retain the strict attestation's output and exit status. If it fails, record the
finding and release/FIPS owner's disposition; later runtime test passes do not
clear that gate.

The runtime probe forwards `FIPS_FEATURES` to its locked, no-default-features
listener tests. It verifies TLS/provider behavior of the exact image; its
generated listener configuration does not load a classifier model. Real model
validation, warmup and evidence in the installed gateway still need the
deployment owner's ModelCar checks.

`test-fips-host` also forwards the selected profile to the inner Make invocation,
including unit, integration and schema suites. Both test packages forward the
native classifier and complexity-policy features; the schema suite validates
configuration, not model inference. Feature passthrough is not FIPS approval:
for example, `openai-files` also enables stores, so qualify the complete selected
store profile rather than inferring support from its successful compilation.

For direct probe invocation, specify the image's features with `--features`.
The default is the published FIPS profile, which excludes the native producer.
Retain host attestation, provider/kernel facts, probe logs and failed reproducers.

## Hand off the evidence

Give the deployment owner the saved image and identity file, or its immutable
published OCI digest, together with the binary comparison, build inputs,
compatibility pins, commands, reports and outstanding findings. A local image ID is not a registry
manifest digest; label it accordingly. Test a fix on the setup that reproduced
its failure and identify the replacement image explicitly.

Use separate statuses for dependency policy, structural FIPS checks, image
build/scan, FIPS-host runtime checks and installed real-model checks. Record
missing stages as pending or blocked. The new classifier pin changes the scalar
cache-miss reservation path. Retain earlier performance receipts with their
original source and placement; matched producer latency qualification remains
open under [#2574](https://github.com/praxis-proxy/ai/issues/2574) until its linked
post-#2658 follow-up passes. FIPS checks do not establish the +10% latency result.
Record the release owner's decision about whether the ModelCar needs separate
qualification.
