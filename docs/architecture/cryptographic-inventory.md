<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 Praxis Contributors -->

# Cryptographic operations inventory

Where the Praxis AI proxy performs cryptography in production, which provider
executes each operation, and its FIPS disposition (#1220). This is a findings
record maintained by hand: no checker re-derives it, and drift here breaks no
build. Update it when a cryptographic operation or provider changes. Two guards
do the enforcing on every PR:

- `[[bans.features]]` in [`deny.toml`](../../deny.toml), run by
  `cargo deny check` (Supply Chain workflow), catches a pinned provider
  rerouting off OpenSSL.
- `cargo fips-check report`, run by `make lint` (`fips-deps`) and the FIPS
  workflow, catches a non-OpenSSL crypto backend crate entering the FIPS image.

Crate versions below are documentary; `Cargo.lock` is the source of truth.

## Build profiles

- **full**: currently `standard` + `opentelemetry` (`make release` and the
  published container). Experimental Responses, the agentic loop and stores
  require explicit opt-in.
- **fips**: the reduced FIPS runtime, built `--no-default-features` with
  `aws-sigv4-filter`, shared from `xtask/src/fips.rs::FIPS_FEATURES`.
  The certificate-only PostgreSQL profile is an experimental opt-in.

`fips ⊆ full`: the FIPS runtime is a subset of the published image. FIPS itself
is **host-activated** (see [`docs/operations/fips.md`](../operations/fips.md)); no build feature
asserts validation.

## Provider selection

The rule is **OpenSSL everywhere**:

- All TLS **except the PostgreSQL store** (data plane, listeners, AI callouts, the
  policy Valkey/Redis store) runs on **rustls with the installed `rustls_openssl`
  CryptoProvider**: `custom-provider`, no bundled `ring`/`aws-lc-rs` backend.
  The provider is installed process-wide at boot, so every later rustls
  primitive (suites, key exchange, signatures, digests, MACs, RNG) executes on
  OpenSSL `libcrypto`.
- All first-party application hashing (AWS SigV4, MCP approval fingerprints,
  routing digests, the Anthropic `safety_identifier`) goes through
  `apis::hash` = **OpenSSL EVP**.

Deliberate exceptions, each scoped in the tables below:

- **aws-lc-rs** executes JWT signature verification only, and only in **full**
  (via `jsonwebtoken`). It is never the TLS executor and must never gain `fips`.
- **RustCrypto `sha2`/`hmac`** drive PostgreSQL SCRAM and some upstream policy
  digests (application-side, full-only), outside the OpenSSL EVP seam.
- `native-tls` backs the PostgreSQL store TLS channel (diverges from the
  rustls data plane; see #1217). It resolves to OpenSSL on Linux and the OS TLS
  stack on macOS/Windows.

### Pinned providers

| Crate | Version | Profiles | Forbidden features (enforced by `cargo deny`) | Expected-on (not enforced) |
| --- | --- | --- | --- | --- |
| `quixotic-plecostomus-rustls-openssl` | 0.4.1 | full, fips | `fips` | `tls12` |
| `openssl` | 0.10.81 | full, fips | `vendored`, `aws-lc`, `aws-lc-fips`, `unstable_boringssl` | — (`OPENSSL_NO_VENDOR=1`) |
| `openssl-sys` | 0.9.117 | full, fips | `vendored`, `openssl-src`, `aws-lc`, `aws-lc-fips`, `bssl-sys`, `unstable_boringssl` | — |
| `rustls` | 0.23.45 | full, fips | `ring`, `aws_lc_rs`, `fips` | `custom-provider` |
| `aws-lc-rs` | 1.18.1 | full | `fips` | `aws-lc-sys` |
| `jsonwebtoken` | 11.1.0 | full | — | `aws_lc_rs` |
| `native-tls` | 0.2.18 | full, fips | — (version pin only) | — |

Only the **forbidden-features** column is machine-enforced; it mirrors the
`[[bans.features]]` `deny` lists in `deny.toml`. cargo-deny could require an
exact feature set (`allow` plus `exact = true`), but that would also reject
every unlisted feature a future dependency update enables, so only the
backend-changing features are guarded. Removing an *expected-on* feature (e.g.
`rustls` `custom-provider`, `rustls_openssl` `tls12`) still passes
`cargo deny check`. Those features carry the OpenSSL routing and are exercised
by the build and the TLS integration tests instead.

## Operations

Disposition legend:

- **non-validated**: a FIPS-approvable algorithm executed by the **system
  OpenSSL** `libcrypto`. It becomes validated when it runs on a FIPS-activated
  host, so the remediation is host activation (`docs/operations/fips.md`,
  unless noted).
- **excluded-from-fips**: the operation executes **outside** the validated
  OpenSSL module (in `aws-lc-rs` or RustCrypto) **or** uses a **non-approved**
  algorithm (MD5, ChaCha20). Host activation **cannot** validate it; the only
  remedies are *replacing* it with an OpenSSL-backed implementation or
  *excluding/disabling* the feature. Every such operation is confined to the
  **full** profile and is **absent from the FIPS image**, so it never affects
  the FIPS build's compliance. The per-row note names the remediation owner.
- **n/a**: encoding, identity or non-security use; no validated primitive
  required.
- **upstream-owned**: implemented and maintained in a Praxis-core/policy crate,
  which owns its FIPS posture. This inventory does not assert it.

### Transport TLS, certificate verification & handshake RNG

| ID | Operation | Algorithm | Provider | Profiles | Disposition |
| --- | --- | --- | --- | --- | --- |
| T1 | rustls CryptoProvider install (process-default) | `rustls_openssl` as the sole provider (no `ring`) | OpenSSL via `quixotic-plecostomus-rustls-openssl` | full, fips | non-validated |
| T2 | Upstream data-plane TLS (proxy → LLM) | TLS 1.2/1.3 client handshake | OpenSSL (installed provider, pingora connector) | full, fips | non-validated |
| T3 | AI subrequest callout TLS (OpenAI web/file search, guardrails, external metering, Anthropic web search; compaction and OpenAI MCP tool callouts in full only) | TLS 1.2/1.3 over `SubRequestConnector` | OpenSSL (installed provider) | full, fips | non-validated |
| T4 | Downstream listener TLS (client → proxy) | TLS 1.2/1.3 server handshake; optional WebPKI client-cert | OpenSSL (installed provider, `ServerConfig`) | full, fips | non-validated |
| T5 | `file_resolve` `file_url` download TLS (SSRF-guarded, redirect-free) | TLS 1.2/1.3 over `SubRequestConnector` | OpenSSL (installed provider) | full, fips | non-validated |
| T7 | Policy Valkey/Redis session-store TLS (`rediss://`) | TLS 1.2/1.3 via `redis` `tls-rustls` | OpenSSL (installed provider, `tokio-rustls`) | full | non-validated |
| T9 | TLS handshake CSPRNG | handshake randoms + key material | OpenSSL `RAND_priv_bytes` (provider `SecureRandom::fill`) | full, fips | non-validated |
| T10 | OTLP exporter outbound TLS (telemetry spans → collector, when a `telemetry.otlp_endpoint` / `OTEL_EXPORTER_OTLP_ENDPOINT` is configured) | OTLP/gRPC: TLS 1.2/1.3 client handshake over tonic HTTP/2, trust anchors via `rustls-native-certs` from the OS native store; OTLP/protobuf (`OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf`): TLS 1.2/1.3 over reqwest + hyper-rustls with `rustls-platform-verifier` | OpenSSL (installed provider; `rustls` via core's exporter — no ring/aws-lc dependency in the lock for either transport) | full | non-validated |
| C1 | Upstream + sub-request server-cert chain & hostname verify | X.509 path + `CertificateVerify` + hostname match | `rustls-webpki` (chain) + OpenSSL (signatures) | full, fips | non-validated |
| C2 | Downstream mTLS client-cert verify | X.509 client-cert path + signature (optional CRL) | `rustls-webpki` + OpenSSL | full, fips | non-validated |
| C5 | OS native trust-store load | load system CA anchors (no primitive) | `rustls-native-certs` (+ `security-framework` macOS, `schannel` Windows) | full, fips | n/a |
| C6 | X.509 peer/chain structural parse | ASN.1 X.509 v3 DER parse (no verify) | `x509-parser` → `der-parser` → `asn1-rs` (rusticata) | full, fips | upstream-owned |

### Certificate / key-material handling

| ID | Operation | Algorithm | Provider | Profiles | Disposition |
| --- | --- | --- | --- | --- | --- |
| C3 | Listener cert + private-key PEM load | PEM→DER decode; PKCS8/PKCS1/SEC1 parse; zeroized on drop | `rustls-pki-types` + `zeroize` | full, fips | n/a |
| C4 | Upstream cert SHA-256 fingerprint (telemetry) | SHA-256 over DER cert (non-secret) | OpenSSL (installed provider) | full, fips | n/a |
| C7 | JWT verification-key ASN.1/PEM parse | PKCS1/PKCS8/SEC1 DER + PEM decode | `simple_asn1` + `pem` (via `jsonwebtoken`) | full | n/a |

### Application hashing & authentication

| ID | Operation | Algorithm | Provider | Profiles | Disposition |
| --- | --- | --- | --- | --- | --- |
| A1 | JWT signature verification (identity authn) | HS256/RS256/PS256/ES256/EdDSA verify (decode-only) | `aws-lc-rs` 1.18.1 (no `fips`) via `jsonwebtoken` | full | excluded-from-fips (runs in aws-lc-rs, not OpenSSL; JWT identity authn is absent from the FIPS image — a FIPS JWT path would need an OpenSSL-backed verifier) |
| A2 | OAuth delegated-token cache-key derivation | keyed HMAC-SHA256 (per-process secret) | RustCrypto `hmac` + `sha2` (upstream policy) | full | upstream-owned |
| A3 | AWS SigV4 signing-key + request signature | HMAC-SHA256 signing-key chain (RFC 2104) | OpenSSL EVP via `apis::hash` | full, fips | non-validated |
| A4 | AWS SigV4 payload & canonical-request hash | SHA-256 | OpenSSL EVP via `apis::hash` | full, fips | non-validated |
| A5 | PostgreSQL SCRAM-SHA-256 SASL auth | SHA-256 / HMAC / PBKDF2 (RFC 5802/7677) | `sqlx-postgres` (RustCrypto `sha2` + `hmac`) | full | excluded-from-fips (RustCrypto, not OpenSSL; the FIPS store uses certificate auth A10/A11, so password SCRAM is off the FIPS path — #1217) |
| A6 | PostgreSQL SCRAM SASLprep normalization | RFC 4013 Unicode normalization (no primitive) | `stringprep` via `sqlx-postgres` | full | n/a |
| A7 | PostgreSQL SCRAM client-nonce RNG | ChaCha20 CSPRNG (OS `getrandom`-seeded) | `rand` → `chacha20` via `sqlx-postgres` | full | excluded-from-fips (ChaCha20 is not an approved DRBG, and runs in RustCrypto; full-only, same store path as A5 — #1217) |
| A8 | PostgreSQL legacy MD5 password auth | `md5(md5(pw‖user)‖salt)` | `md-5` via `sqlx-postgres` | full | excluded-from-fips (MD5 is not FIPS-approved; disable `md5` auth on the server and use SCRAM or cert auth; full-only — #1217) |
| A9 | PostgreSQL cleartext password auth | cleartext (confidentiality via A10 TLS) | `secrecy`-wrapped (no local primitive) | full | n/a |
| A10 | PostgreSQL store TLS handshake + cert verify | TLS 1.2/1.3, X.509 chain + hostname (`verify-full`) | `sqlx-postgres` → `native-tls` → OpenSSL / OS TLS | full, fips | non-validated (#1217) |
| A11 | PostgreSQL store client-cert mutual TLS | TLS mutual auth with client PEM cert/key | `sqlx-postgres` → `native-tls` → platform TLS | full, fips | non-validated (#1217) |
| A12 | HTTP Basic Auth credential verify | unsalted SHA-256, constant-time compare | OpenSSL EVP SHA-256 + `subtle` (core builtin) | full, fips | upstream-owned |

### Identity & change-detection digests

Non-secret SHA-256 digests via OpenSSL EVP (`apis::hash`) unless noted.

| ID | Operation | Algorithm | Provider | Profiles | Disposition |
| --- | --- | --- | --- | --- | --- |
| H1 | MCP approval target-identity fingerprint (binds approval → destination) | SHA-256, length-framed, key-sorted | OpenSSL EVP | full | non-validated |
| — | MCP approval owner / credential / forwarded-header sub-fingerprints (components of H1) | domain-separated SHA-256 | OpenSSL EVP | full | non-validated |
| H2 | Routing candidate `stable_id` fallback | SHA-256 (fallback only) | OpenSSL EVP | full, fips | n/a |
| H3 | Routing overlay change-detection hash | SHA-256 over file bytes | OpenSSL EVP | full, fips | n/a |
| H4 | Routing overlay semantic self-check | SHA-256 over JCS/RFC-8785 subset | OpenSSL EVP | full, fips | n/a |
| — | Anthropic `user_id` → `safety_identifier` | SHA-256 lowercase hex (pseudonymization) | OpenSSL EVP | full, fips | n/a |
| — | SSE item change-digest; MCP `tools/list` opaque id | 64-bit SipHash-1-3 (std `DefaultHasher`) | Rust std (non-crypto) | full/[full] | n/a |
| P1 | Policy session-identity binding | SHA-256 (anti-forgery) | RustCrypto `sha2` (upstream policy) | full | upstream-owned |
| P2 | Valkey session-store key-name derivation | SHA-256(`session_id`) (non-secret) | RustCrypto `sha2` (upstream policy) | full | n/a |

### Random number generation & identifiers

| ID | Operation | Algorithm | Provider | Profiles | Disposition |
| --- | --- | --- | --- | --- | --- |
| R-1 | Load-balancing candidate selection RNG | ChaCha thread-RNG uniform draw | `rand` → `chacha20` → `getrandom` | full, fips | n/a |
| R-2 | Correlation / idempotency IDs (`resp_`; `conv_` in full only) | microsecond clock + one-time seed + counter | praxis-core `IdGenerator` | full, fips | upstream-owned |
| R-3 | MCP session id (`mcp-session-id`) | predictable `IdGenerator` id | praxis-core `IdGenerator` | full, fips | upstream-owned |
| R-4 | OAuth delegator per-process cache-key secret | 32-byte OS CSPRNG draw (keys A2) | `getrandom` (upstream policy) | full | upstream-owned |

## Reviewed non-primitives

Several crates with crypto-family names resolve into the graph without being
operations: support/trait layers (`digest`, `crypto-common`, `const-oid`,
`untrusted`), build-host code generators (`*-derive`, `openssl-macros`,
`tiny-keccak`), FFI companions, and naming coincidences (`aws-smithy-*`,
`openssl-probe`, `spin`, `blake2` as a non-secret Pingora cache key). None
executes a security primitive on the request path. A crate on the FIPS denylist
may never be classified here: a denied name is a real primitive, so it is
tracked as an operation or blocked by `cargo fips-check report`.

`rand_xoshiro` is present through `metrics-util`, but the pinned
`metrics-exporter-prometheus` uses `AtomicBucketInstant` for histograms and
never constructs the `AtomicSamplingReservoir` that draws from Xoshiro256**,
so there is no Prometheus sampling RNG operation to inventory.
