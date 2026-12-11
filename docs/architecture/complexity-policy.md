# Complexity policy

The experimental `complexity-policy` feature implements RHAIGW-513 inside
`model_selection`. It maps typed complexity evidence to a permitted published
public model and reuses the existing identity writer and `intelligent_route`.
Cost/sensitivity-based selection is **N/A for this preview**. There are no
cost/sensitivity fields or multi-signal placeholders.

## Configuration and publication

See [the executable example](../../examples/configs/complexity-policy.yaml).
Its publication overlay and classifier revisions are controlled fixtures.
With no evidence producer installed, it returns an OpenAI-shaped 503; it does
not simulate classification in production.

Set `mode: auto_route` and add `complexity_policy` with:

- `revision`: bounded operator revision, changed for every policy update.
- `overlay_file`: the same versioned routing overlay used by `intelligent_route`.
- `expected_overlay_scope`: all four of `network`, `gateway`, `namespace`,
  and `local_site`, required and checked against the envelope.
- `allowed_sites`: the gateway's explicit residency boundary.
- `classifier`: the qualified `classifier_id`, `model_revision`,
  `tokenizer_revision`, and `taxonomy_revision` tuple.
- `mappings`: SIMPLE, MEDIUM, COMPLEX and/or REASONING entries with a public
  `model` and optional nonnegative finite `min_margin`.
- `on_failure`: explicit per-reason `fallback` with a public `model`, or
  `reject` with status 429 or 503. Unspecified failures reject with 503;
  local/remote overload defaults to 429 and cannot use a fallback.

There is no second model-to-pool table. Policy resolves references against the
existing overlay's inference-model candidates. The existing bounded reader,
scope checks, integrity checks and candidate validation are reused. All normal
and fallback targets must exist, and **every** candidate for each target,
including draining/affinity candidates, must be inside `allowed_sites`.

The publication producer is a trust boundary: it must derive this overlay from
published MaaS/catalog models and reconciliation-approved destinations. An
arbitrary operator-authored routing file is not proof of MaaS publication. This
change does not add a MaaS client or CRD controller. The joined deployment must
qualify that publication adapter; the supplied fixture is not that evidence.
Caller-specific entitlement and dynamic residency reconciliation remain with
their authoritative owners. A gateway-wide site allowlist must not be advertised
as per-caller enforcement. Model-aware authorization still runs after selection.

## Execution and ownership

```text
512 evidence producer (auto-route pipeline only)
  -> model_selection: complexity policy + configured degradation handoff
  -> final public body model + X-Gateway-Model-Name
  -> model-aware authorization / quota / guardrails
  -> intelligent_route: validated public model to pool cluster
  -> existing load balancer / serving path -> EPP replica selection
```

512 owns transport, input extraction/completeness, correlation and evidence
validation. Its adapter publishes `ComplexityEvidence` into request extensions
before model_selection's body hook. The policy consumes that borrowed value; it
does not parse prompts or call the classifier. This is a consumer projection,
not a claim that the proposed #2338 type/API has already landed. Missing evidence
is explicit. Never populate this extension from client headers.

Only the top received label is considered. An unknown/unmapped top label never
causes a search for a convenient lower-ranked label. Rankings must be nonempty,
bounded to the four-label complexity contract, unique, descending, and finite.
`min_margin` compares top-minus-second scores; an absent second entry is a
distinct failure. Raw scores are not assumed to be probabilities. The exact
classifier tuple must match before a margin is used; thresholds must be qualified
with the actual pinned classifier. Ties pass only if the configured threshold
allows them. Without a margin rule, a top-1 ranking is accepted.

The failure table is the explicit mapping/fallback boundary for RHAIGW-515; it
does not implement transport retries, admission, deadline handling, or queues.
The adapter preserves local/remote deadline, local/remote overload, transport
unavailability, application unavailability, abstention, unsupported input,
rejected calls and invalid evidence as different `DegradeReason` values. Mapping
adds missing evidence, unknown/unmapped label, missing/low margin and revision
mismatch. It never uses the client model or implicitly selects the largest model.

516 remains the sole final model-identity writer. Its existing parser, spoof
protection, request rewrite and effective-response header are reused. Optional
KServe backend-name translation may change the body model afterwards while
retaining the public identity. Responses/SSE are not buffered by this policy.
The selected-upstream check uses Core's standard 10 MiB JSON buffer cap;
configured pipeline limits may be stricter.
Respect-client configurations have neither complexity policy nor a classifier
producer; adding a policy to respect mode is a configuration error.

## Route binding and reload

Each successful/fallback decision installs a proxy-owned binding to the exact
publication fingerprint and public model. `intelligent_route` checks it before
management, preselected-cluster and affinity shortcuts, then records the selected
cluster. A selected-upstream check in model_selection refuses forwarding if the
router did not verify the binding, a later filter changed the cluster, or the
public header changed. A catch-all router therefore cannot silently replace the
required pool resolver. This semantic path currently requires intelligent_route;
other router integrations need the same verified binding contract.

Use the existing **whole-pipeline configuration reload**. Publish the new overlay
at an immutable generation-specific path, update both references and policy
revision in YAML, then atomically replace the YAML. All references are validated
before the candidate pipeline is installed. A failed build retains the previous
pipeline; in-flight requests retain their generation. No new watcher or mutable
global selector is introduced.

Disable the router's independent overlay watcher for this path. If an independent
reload does occur, a publication mismatch returns 503 until the policy/router
generations agree; it never chooses from an unvalidated destination set. A rolling
deployment with pinned generation-specific files is also supported. Revocation
of an old generation still needs the platform's normal admission/draining process.

## Observation and acceptance

`praxis_ai_complexity_policy_decisions_total` has `chosen_model`,
`complexity_label`, `policy_revision`, `outcome` and `degrade_reason` labels.
Unknown classifier text becomes `unknown`; no prompt, session/request identifier,
or remote error text is a label. Configured identities are bounded. Revision
churn creates historical time series, so use deployment revisions, not request
IDs, and apply the existing metrics retention policy. The same fields are
published under `complexity_policy.*` metadata and debug events. A successful
decision records selection, not authorization or inference success. A later
route mismatch is a routing failure, not a successful backend invocation.

Run:

```console
cargo test -p praxis-ai-filters --features complexity-policy --lib complexity_policy
cargo test -p praxis-tests-integration --features complexity-policy --test suite complexity_policy
```

The HTTP suite uses a test-only evidence producer, distinct capturing pools and
an authorization witness. It proves the policy/identity/routing composition,
fallback/error behavior and anti-spoofing. The real 512 client, publication
producer, Authorino/Kuadrant and HTTPRoute/InferencePool/EPP deployment are not
substituted by those fixtures. Before closing the Jira acceptance criteria,
retain live classification, authorization identity, actual pool/replica, reload,
and telemetry evidence with exact service/model/configuration revisions.

Dependencies: [513](https://redhat.atlassian.net/browse/RHAIGW-513),
[512 consumer contract](https://github.com/praxis-proxy/ai/issues/2338),
[516 identity writer](https://github.com/praxis-proxy/ai/pull/2272),
[515 failure policy](https://redhat.atlassian.net/browse/RHAIGW-515), and
[514 pipeline integration](https://redhat.atlassian.net/browse/RHAIGW-514).
