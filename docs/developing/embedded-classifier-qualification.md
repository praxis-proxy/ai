# Qualify a classifier-enabled gateway build

For the gateway owner completing [#2622](https://github.com/praxis-proxy/ai/issues/2622).
Build and assess one immutable gateway image, then hand that same image and its
receipts to the deployment owner. ModelCar publication, mounting and installed
readiness belong to [#2567](https://github.com/praxis-proxy/ai/issues/2567).

## Select and record the inputs

Start from a named source revision and committed lockfile. For local changes,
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
export QUALIFICATION_RUN=$(date -u +%Y%m%dT%H%M%SZ)-$$
export FIPS_FEATURES=aws-sigv4-filter,llmd-semantic-classifier
export IMAGE=localhost/praxis-ai-embedded-qualification-$QUALIFICATION_RUN
export FIPS_CHECK_IMAGE=localhost/praxis-ai-embedded-qualification-report-$QUALIFICATION_RUN
export FIPS_TOOLCHAIN_IMAGE=localhost/praxis-ai-embedded-toolchain-$QUALIFICATION_RUN
export FIPS_TARGET_DIR=target/embedded-qualification-$QUALIFICATION_RUN
```

These are qualification overrides. The published FIPS profile stays unchanged.
Adopting a new classifier pin belongs to [#2632](https://github.com/praxis-proxy/ai/issues/2632);
record the pin actually assessed rather than assuming an upstream merge changed it.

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
make fips-smoke
make fips-scanner fips-oc
make fips-scan
make fips-image-save
```

Do not proceed past a failed gate without recording it. `fips-deps` assesses
the selected normal/build graph and source guards; it does not build or qualify
a runtime image. `fips-check` builds on UBI with Red Hat's toolchain, runs the
provider tests and assesses the resulting binary. `fips-scan` checks the runtime
image. A native dependency-policy/audit pass is separate from these checks.

Run the existing [embedded producer checks](../guides/embedded-classifier.md)
against the same source and compatible pinned artifact. They cover real
inference, warmup/reload recovery, bypass, policy and representative degradation.
Record results separately from the image/FIPS results.

## Verify on a FIPS-enabled target

A non-FIPS workstation can collect structural and build evidence, but cannot
complete this step. On the intended FIPS-enabled RHEL target, use the same
exported settings and load the image archive with its saved identity file:

```console
make fips-image-load
make fips-host-check
make fips-toolchain
make test-fips-host
make fips-runtime-probe
```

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
published OCI digest, together with the build inputs, compatibility pins,
commands, reports and outstanding findings. A local image ID is not a registry
manifest digest; label it accordingly. Test a fix on the setup that reproduced
its failure and identify the replacement image explicitly.

Use separate statuses for dependency policy, structural FIPS checks, image
build/scan, FIPS-host runtime checks and installed real-model checks. Record
missing stages as pending or blocked. Retain earlier performance receipts with
their original source and placement; reassess latency if a fix changes executed
inference, caching or scheduling. Record the release owner's decision about
whether the ModelCar needs separate qualification.
