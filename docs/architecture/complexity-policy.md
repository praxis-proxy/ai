# Complexity policy

The experimental `complexity-policy` feature implements the policy in [#2339] inside
`model_selection`. It maps typed complexity evidence to a permitted published
public model and reuses the existing identity writer and `intelligent_route`.
Cost/sensitivity-based selection is **N/A for this preview**. There are no
cost/sensitivity fields or multi-signal placeholders. If those signals become
required, the classifier owner must first define their versioned evidence and
score semantics. A policy implementation can then combine qualified signals
behind the same `SemanticModelSelector` boundary; model publication checks,
the final identity writer, pool routing and endpoint selection remain shared.
This preview does not introduce a generic multi-signal configuration.

## Configuration and publication

See [the executable example](../../examples/configs/complexity-policy.yaml).
Its publication overlay and classifier revisions are controlled fixtures.
With no evidence producer installed, it returns an OpenAI-shaped 503; it does
not simulate classification in production.

Configure `model_selection` in `auto_route` mode using the generated
[configuration reference](../filters/routing/model_selection.md#configuration),
including its nested `complexity_policy` fields. Missing failure entries reject
with 503. Overload always rejects with 503. Configure the same `unavailable`
action for classifier timeouts while the caller has budget. An expired caller
deadline rejects before inference.

When updating a preview config, replace transport-specific `on_failure` keys:
use `overload` for local or remote overload, `unavailable` for unavailability
and classifier timeouts, and `invalid_evidence` for missing or unusable
rankings. Supply `score_semantics` and an explicit `min_margin` for each mapping.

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
#2338 evidence producer (auto-route pipeline only)
  -> model_selection: complexity policy + configured degradation handoff
  -> final public body model + X-Gateway-Model-Name
  -> model-aware authorization / quota / guardrails
  -> intelligent_route: validated public model to pool cluster
  -> existing load balancer / serving path -> EPP replica selection
```

#2338 owns the producer, input extraction and completeness, and correlation.
Its adapter normalizes the result into `ComplexityEvidence` in request
extensions before model selection's body hook. Its producer filter belongs in
the auto-route pipeline only. This handoff still needs the production #2338
adapter. Never populate it from client headers.

Only the top received label is considered. An unknown/unmapped top label never
causes a search for a convenient lower-ranked label. The policy validates the
current handoff's ranking once. It requires two to four unique, known labels in
descending order and finite scores. Keep the check in one place if the producer
later supplies a validated ranking type.
`min_margin` compares top-minus-second raw scores and is required for each
mapping. A margin equal to the threshold passes this check. Qualify thresholds
against the pinned classifier, model, tokenizer, taxonomy and documented
`score_semantics` identifier. Raw scores carry the meaning of that contract.

#2351 chooses degradation by outcome. `not_attempted` uses `abstain` for
unsupported or over-limit input. Missing, malformed, or incompatible rankings
use `invalid_evidence`. Adapter-specific detail goes into bounded
`classifier_cause` observations. For a remote adapter, map `INVALID_ARGUMENT`
to `NotAttempted` only when trusted structured information identifies an
unsupported input or documented limit. Otherwise report `InvalidEvidence`.
Cancellation and work release belong to the runtime and producer. Fallback
targets come from `on_failure` and use the same publication, residency and
authorization checks as normal targets.

The merged #2272 filter remains the sole final model-identity writer. Its existing parser, spoof
protection, request rewrite and effective-response header are reused. Optional
KServe backend-name translation may change the body model afterwards while
retaining the public identity. Responses/SSE are not buffered by this policy.
The selected-upstream check inherits the listener request and buffering limits;
enabling the policy does not impose a separate 10 MiB ceiling.
The example rejects non-POST chat requests with 405 and other paths with 404,
before an untrusted routing hint can reach a pool. Its router is scoped to the
same POST Chat Completions operation as selection.
Respect-client configurations have neither complexity policy nor a classifier
producer; adding a policy to respect mode is a configuration error.

## Route binding and reload

Each successful/fallback decision installs a proxy-owned binding to the exact
publication fingerprint and public model. `intelligent_route` checks it before
management, preselected-cluster and affinity shortcuts, then records the selected
cluster. A selected-upstream check in model_selection refuses forwarding if the
router did not verify the binding, a later filter changed the cluster, or the
public header changed (including pending downstream header mutations). A catch-all
router therefore cannot silently replace the required pool resolver in a validated
listener. Before activation, the AI listener
builder rejects branches before selection, selection conditions other than stable
method/path predicates, nested/repeated policy selectors, fail-open selectors and
iterative request routers. Branches after selection retain the mandatory final
check. This is a deliberately restricted preview contract, not a general control-flow
analyzer. Custom pipeline builders must call
`praxis_ai::validate_complexity_policy_pipeline` over the expanded listener entries
and chains before constructing a pipeline. The same validation runs on reload;
an invalid candidate retains the previous valid pipeline. This semantic path
currently requires intelligent_route; other integrations need the same binding contract.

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
cargo test -p praxis-tests-integration --features complexity-policy,openai-mcp-tools --test suite complexity_policy
```

The ignored `complexity_policy_evaluation_benchmark` test measures the pure
four-label mapping/margin evaluation; run it with the unit-test command plus
`-- --ignored --nocapture`. It excludes classifier and gateway latency.

The HTTP suite uses a test-only evidence producer, distinct capturing pools and
an authorization witness. It proves the policy/identity/routing composition,
fallback/error behavior and anti-spoofing. The real #2338 client, publication
producer, Authorino/Kuadrant and HTTPRoute/InferencePool/EPP deployment are not
substituted by those fixtures. Before closing the joined acceptance criteria,
retain live classification, authorization identity, actual pool/replica, reload,
and telemetry evidence with exact service/model/configuration revisions.

Dependencies: [classifier evidence #2338](https://github.com/praxis-proxy/ai/issues/2338),
[merged identity writer #2272](https://github.com/praxis-proxy/ai/pull/2272),
[failure policy #2351](https://github.com/praxis-proxy/ai/issues/2351), and
[pipeline integration #2428](https://github.com/praxis-proxy/ai/issues/2428).

[#2339]: https://github.com/praxis-proxy/ai/issues/2339
