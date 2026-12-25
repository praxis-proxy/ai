<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 Praxis Contributors -->

# PPE identity responsibility matrix

How each AI-layer identity component behaves today, where PPE's
`AuthenticatedIdentity` overlaps, what gaps remain, and the justified
disposition for each component when PPE becomes the canonical identity
source.

Reader: staff engineer or praxis-core maintainer deciding which AI-layer
components require code changes for PPE identity integration (RHAI-57300
epic).

## Disposition legend

| Disposition | Meaning |
|---|---|
| **retain** | Component works unchanged with PPE-supplied identity; no code changes needed |
| **adapt** | Component needs code changes in the AI layer to consume `AuthenticatedIdentity` or change its keying strategy |
| **adapt-upstream** | Requires praxis-core changes before the AI layer can adapt |

## Summary matrix

| Component | Current responsibility | Identity carrier | PPE overlap | Gap | Disposition | Upstream |
|---|---|---|---|---|---|---|
| `state_owner` | Resolves the `StateOwner` triple from static configuration, trusted ingress headers, or both | `StateOwner` extension | `Policy` variant reserved for PPE but rejects at config time | No implementation behind the `Policy` stub; claim-to-triple mapping undefined | **adapt** | Possibly (claim mapping) |
| `project_state_owner_headers` | Projects `StateOwner` to destination headers | `StateOwner` extension | None — consumes `StateOwner` generically | None | **retain** | No |
| `callout_credentials` | Captures per-user secrets from ingress headers | `CalloutCredentials` extension | None — credential capture is orthogonal to identity | None | **retain** | No |
| MCP broker | Keys backend sessions and tool catalogs on credential fingerprint | `CredentialFingerprint` (SHA-256 of forwarded headers) | Credential-based keying breaks on token refresh; PPE provides stable subject | Session and catalog keying must use verified identity when present | **adapt** | Possibly (principal key contract) |

## Component details

### 1. `state_owner` — adapt

#### Current behavior

`StateOwnerConfig` has four variants (`apis/src/state_owner.rs:84-109`):

- `SingleTenant` — static owner from configuration (tenant id only;
  issuer and subject use built-in constants)
- `TrustedOwner` — versioned assertion from a single trusted header
- `TrustedHeaders` — owner assembled from independently configured
  headers or static values
- `Policy` — reserved stub for PPE integration

The `Policy` variant (`apis/src/state_owner.rs:104-108`) has a `header`
field. The `from_config()` handler (`apis/src/state_owner.rs:276-282`)
validates the header name, then immediately returns:

```
state_owner: 'policy' mode requires the PPE integration
```

The doc comment at line 262 explains: *"policy is intentionally rejected
until the PPE integration is present, so selecting it can never silently
degrade to owner-only authorization."* A unit test at
`apis/src/state_owner/tests.rs:158-165` asserts the rejection.

**StateOwner triple.** Defined in `store/src/owner.rs` as three
`Arc<str>` components: `tenant_id`, `issuer`, `subject`. Each must be
nonempty, at most 1024 bytes, and free of control characters.

**AuthenticatedIdentity fields.** Defined in
`praxis/crates/filter/src/extensions.rs:104-113`:

- `subject_id: String` — stable subject identifier
- `roles: BTreeSet<String>` — not needed for the owner triple
- `teams: BTreeSet<String>` — not needed for the owner triple
- `custom_claims: BTreeMap<String, String>` — provider-mapped JWT claims

The `policy` filter builds `AuthenticatedIdentity` from the PPE
`IdentityPayload` at `praxis/crates/filter/src/builtins/http/security/
policy/filter.rs:1995-2006`, passing `subject.claims` as custom claims.

**Issuer claim contract.** The `custom_claims()` getter
(`extensions.rs:149-158`) documents: *"Registered JWT claims and claims
promoted to typed fields are excluded."* The standard JWT `iss` claim is
a registered claim (RFC 7519 §4.1.1) and may not appear in
`custom_claims()` by default. PPE's JWT tests show that
`claims: { include: [iss] }` can explicitly retain `iss` in
`subject.claims`, but the Core getter's documented contract excludes
registered claims. This contract must be reconciled before the issuer
mapping can rely on `iss` through `custom_claims()`.

#### Proposed behavior

**JWT-claim-to-owner-triple mapping.** The `Policy` variant must map:

| Owner component | Source |
|---|---|
| `subject` | `AuthenticatedIdentity.subject_id()` |
| `tenant_id` | Configurable custom claim name (e.g. `org_id`, `tenant`) from `custom_claims()` |
| `issuer` | Configurable custom claim name from `custom_claims()`, or a configured static value |

The issuer source cannot default to the standard JWT `iss` claim because
`custom_claims()` excludes registered claims. Options: (a) the PPE
policy explicitly includes `iss` via `claims: { include: [iss] }` and
the operator configures `issuer_claim: iss`, (b) the operator uses a
non-registered custom claim, or (c) the operator configures a static
issuer value. If the design requires transparent access to `iss`, an
upstream accessor must be added to `AuthenticatedIdentity`.

The `Policy` variant config should accept `tenant_id_claim` and
`issuer_claim` fields (or `issuer_static`) naming the sources.

**What changes.** Replace the rejection handler in `from_config()` with
an implementation that:

1. Reads `AuthenticatedIdentity` from `ctx.extensions` in `resolve()`
   instead of a header.
2. Extracts tenant and issuer from the configured claim names or static
   values.
3. Constructs `StateOwner::from_trusted_parts(tenant_id, issuer, subject)`.
4. Does **not** insert `StateOwnerIngressHeaders` — the owner came from
   an extension, not ingress headers. This is correct: there are no raw
   ingress headers to strip.

**Key detail.** The `header` field on the existing `Policy` variant was a
placeholder for future use. The adapted implementation reads
`AuthenticatedIdentity` from extensions, not from a header. The variant's
config shape will change.

### 2. `project_state_owner_headers` — retain

#### Current behavior

`apis/src/project_state_owner_headers.rs` reads `StateOwner` from
`ctx.extensions` (line 93) and projects it to configured destination
headers (`tenant_header`, `subject_header`, optional `issuer_header`). It
fails closed with 401 when no `StateOwner` is present.

The `strip_ingress_headers()` function (line 137-148) reads
`StateOwnerIngressHeaders` from extensions. When the extension is absent,
the function does nothing.

#### Why retain

This filter consumes `StateOwner` generically — it does not know or care
how the owner was produced. When the adapted `state_owner` filter
constructs a `StateOwner` from `AuthenticatedIdentity`, this filter works
unchanged.

When `StateOwnerIngressHeaders` is absent (the PPE path, since the owner
came from an extension rather than ingress headers), `strip_ingress_headers()`
does nothing. This is correct behavior: there are no raw ingress headers
to strip, so the outbound projection proceeds without interference.

**No PPE references.** `grep -rn "AuthenticatedIdentity"
apis/src/project_state_owner_headers.rs` returns zero results.

**Upstream required:** No.

### 3. `callout_credentials` — retain

#### Current behavior

`apis/src/callout_credentials.rs` captures raw secrets from ingress
headers into typed slots:

- `credential_slots: BTreeMap<String, SecretString>` — per-user secrets
  for web search, file search, and MCP connectors, keyed by config-static
  slot id, sourced from arbitrary ingress headers.
- `assertion_slots: BTreeMap<String, SecretString>` — MCP gateway
  authorization assertions, sourced exclusively from the fixed
  `x-mcp-authorized` header.

Identity staging in `apis/src/callout_identity.rs` reads `StateOwner`
from extensions and optionally resolves a credential from a named slot:

- `stage_callout_identity()` (line 301) — for non-MCP callouts
- `stage_mcp_callout_identity()` (line 248) — for MCP callouts, adding
  an optional authorization assertion

#### Why retain

Credential capture is orthogonal to identity source. Both staging
functions read `StateOwner` generically from extensions — a PPE-sourced
`StateOwner` works without change. Neither `callout_credentials.rs` nor
`callout_identity.rs` references `AuthenticatedIdentity`.

**MCP assertion slots.** The `x-mcp-authorized` assertion slot is a
credential-forwarding mechanism, not an identity mechanism. The assertion
carries an opaque gateway authorization distinct from the per-user bearer
credential sent in `Authorization`. It does not determine *who* the
caller is. This slot is assessed with the MCP broker below in the context
of credential forwarding, not identity resolution.

**No PPE references.** `grep -rn "AuthenticatedIdentity"
apis/src/callout_credentials.rs apis/src/callout_identity.rs` returns
zero results.

**Upstream required:** No.

### 4. MCP broker — adapt

#### Current behavior

The broker has two identity-sensitive keying mechanisms:

**Session keying.** `BoundSession` (`filters/src/agentic/mcp/broker/
sessions.rs:65-88`) stores a `CredentialFingerprint` — a SHA-256 hash of
the forwarded credential headers, computed by `credential_fingerprint()`
(line 552-565). `ensure_session()` (`broker/mod.rs:1400-1424`) checks if
the credential fingerprint matches the existing session; a mismatch
(e.g. from token refresh) triggers a new backend handshake and replaces
the session. Gateway `DELETE` only removes sessions matching the caller's
fingerprint (`remove_owned` treats mismatched credentials as foreign).

**Catalog keying.** `CatalogCaller` (`filters/src/agentic/mcp/broker/
discovery.rs:69-83`) wraps a `CredentialFingerprint`. Each caller has
its own tool catalog, keyed on this fingerprint. Stateless discovery
(without a backend session) uses an empty forwarded-header set, so all
stateless callers share a single discovery partition today.

**Forward headers.** `BackendSessionsConfig.forward_headers` defaults to
`["authorization"]`. These headers are copied from the client request to
every backend handshake exchange. Reserved and protocol-owned headers are
rejected at config validation time.

The existing code explicitly documents the planned change.
`CatalogCaller` (discovery.rs:69-74):

> *Today this is the fingerprint of the forwarded credential headers, the
> same value backend sessions are bound to. Once the policy filter
> publishes a verified identity (#2191 Phase 4), build it from that
> identity instead, so a refreshed or re-minted token keeps the caller's
> catalog.*

And the module doc (discovery.rs:12):

> *Which tools a caller may see and call is a policy decision, made
> outside the broker (#2191 Phase 4).*

#### Proposed behavior

**Principal key.** `AuthenticatedIdentity.subject_id()` alone is not
guaranteed unique across issuers or tenants. A collision-resistant
principal key must include trusted issuer and tenant context — for
example, a hash of `(tenant_id, issuer, subject)` derived from the
`StateOwner` triple once it is populated from PPE, or `subject_id`
combined with a trust-domain qualifier from `custom_claims`. The
principal key contract (what fields compose it, what uniqueness it
guarantees) must be settled before implementation.

**What changes.**

- **Catalog keying**: `CatalogCaller` should be constructed from the
  collision-resistant principal key when `AuthenticatedIdentity` is
  present, falling back to `CredentialFingerprint` when no authenticated
  identity exists. Whether this change applies to the stateless
  discovery cache or only to session-based discovery is deferred to
  #2327.
- **Session keying**: Session lookup should optionally bind to the
  principal key instead of credential fingerprint. The forwarded
  credential headers must still be stored — they are needed for backend
  handshakes and session termination.
- **Session lifecycle consistency**: The same principal key must be used
  for session lookup, pending handshakes, *and* gateway DELETE ownership
  checks. If only lookup changes but `end_gateway_session` still
  fingerprints the new headers, a refreshed token reuses the session on
  POST but gets 409 on DELETE. The DELETE acceptance criterion from
  #2388 must be met. The forwarded credential headers remain stored for
  backend termination, but the ownership check on DELETE must match the
  lookup key.
- **Credential forwarding**: The `forward_headers` mechanism does not
  change. What changes is the key identifying "the same caller" — a
  stable identity instead of a raw credential hash.

**Why this matters.** Under the current scheme, token refresh creates a
new `CatalogCaller` (losing the cached tool listing) and triggers a
session mismatch (causing a new backend handshake). Under PPE, the
verified identity survives token refresh, so catalogs persist and
sessions are reused across credential rotation.

**Backward compatibility.** Both keying modes must coexist: when
`AuthenticatedIdentity` is present, use the principal key; otherwise,
fall back to the credential fingerprint. This ensures the broker works
in pipelines that do not include the `policy` filter.

**Upstream required.** No. `AuthenticatedIdentity` is already published
as a typed extension by the praxis-core `policy` filter. The broker reads
it from `ctx.extensions`.

**Related: per-server provider credential binding.** The routed provider
credential injection design (praxis-proxy/policy#415, tracking
praxis-proxy/policy#380) plans to replace `credential_inject` with
PPE-managed credential binding via an authorize-then-bind flow. The MCP
broker is an uncovered case in that design: a single request fans out to
multiple MCP servers, each needing its own provider credential, and the
broker makes those callouts during body pre-read before `on_request`.
Issues praxis-proxy/ai#2386 and praxis-proxy/ai#2333 track per-server
credential binding for the broker. That work is a separate scope from the
identity-based session and catalog keying documented here — the two
intersect at the broker but address different responsibilities (provider
credential selection vs. caller identity resolution).

## `StateOwnerConfig::Policy` activation path

The end-to-end activation path for the `Policy` mode, once implemented:

1. The PPE `policy` filter runs the `identity.resolve` hook chain (JWT
   validation, API key resolution, etc.) and publishes
   `AuthenticatedIdentity` into `ctx.extensions`.

2. The `state_owner` filter, configured with `mode: policy`, reads
   `AuthenticatedIdentity` from extensions.

3. It extracts the owner triple:
   - `subject` from `subject_id()`
   - `tenant_id` from the claim named by `tenant_id_claim` in
     `custom_claims()`, or a configured static value
   - `issuer` from the claim named by `issuer_claim` in
     `custom_claims()`, or a configured static value

4. It constructs `StateOwner::from_trusted_parts(tenant_id, issuer,
   subject)`, which validates each component (nonempty, ≤1024 bytes,
   no control characters).

5. It inserts the `StateOwner` into `ctx.extensions`. No
   `StateOwnerIngressHeaders` is inserted.

6. Downstream filters (`project_state_owner_headers`, callout identity
   staging) consume the `StateOwner` from extensions as they do today.

**Filter ordering.** The `policy` filter must appear before `state_owner`
in the pipeline so that `AuthenticatedIdentity` is available when
`state_owner` resolves. Today `mode: policy` rejects at configuration
time, so this ordering is a requirement for the future implementation,
not a currently enforced runtime guarantee. The implementation should
fail closed (401) when `AuthenticatedIdentity` is absent and
`mode: policy` is configured.

## Upstream praxis-core changes

| Change | Crate | Needed for | Status |
|---|---|---|---|
| Reconcile `custom_claims()` contract with `iss` retention | praxis-core `AuthenticatedIdentity` | `state_owner` Policy mode: issuer component | The getter documents registered claims as excluded, but PPE's JWT `claims: { include: [iss] }` retains `iss` in `subject.claims`. Reconcile before relying on this path. |
| Configurable claim mapping in PPE policy documents | praxis-core PPE engine | `state_owner` Policy mode: flexible tenant/issuer claim names | Likely already supported via PPE policy claim mapping; verify |
| Define collision-resistant principal key contract | praxis-core `AuthenticatedIdentity` or AI layer | MCP broker: session and catalog keying | `subject_id` alone is not globally unique across issuers/tenants; settle the composite key contract before implementation |

The `project_state_owner_headers` and `callout_credentials` changes are
entirely in the AI layer — no upstream changes required. The MCP broker
adaptation may require upstream work depending on the principal key
design.

## Related

- [Routing facts](routing-facts.md): documents the three-identity-carrier
  open question (line 70-73).
- [Agentic protocols](agentic-protocols.md): documents session lifecycle
  and credential binding for MCP and A2A.
- [Outbound callouts](outbound-callouts.md): documents the callout target
  model and credential injection.
