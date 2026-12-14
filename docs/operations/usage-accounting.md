# Manage shared usage budgets

The WebSocket filter can run without a database driver. Use it for ingress
limits, metering or PPE quotas with Limitador. To share durable reservations
across replicas, enable a storage driver at build time and select it in the
accounting policy. PostgreSQL is currently the only durable driver. The
deployment owner manages the service, schema, secrets, backups and recovery.

**Future Kuadrant MCP Gateway integration** can reuse the tool admission boundary
described below. The implementation today runs in the existing Praxis HTTP
classifier. The examples and tests cover that classifier only. Gateway routing,
service discovery and interoperability testing remain future work.

| Traffic | Feature on `praxis-ai-proxy` | Example |
| --- | --- | --- |
| Signed access tokens and upstream WSS with shared budgets | `responses-websocket-filter,usage-accounting-postgres` | [OIDC and WSS](../../examples/configs/responses-websocket-oidc.yaml) |
| Workload certificates with shared budgets | `responses-websocket-filter,usage-accounting-postgres` | [Mutual TLS](../../examples/configs/responses-websocket-mtls.yaml) |
| Tool calls for future Kuadrant MCP Gateway integration | `usage-accounting-postgres` | [Classifier](../../examples/configs/mcp-tool-budgets.yaml) |
| Independent Limitador quota | `responses-websocket-filter,basic-auth-filter` | [PPE](../../examples/configs/responses-websocket.yaml) |

See the [sequence diagram](../../examples/README.md#managed-responses-websockets)
and [filter reference](../filters/control/responses_websocket.md). Managed
WSS requires the Praxis core session projection and cluster handshake APIs.

## Choose how to enforce quotas

Every WebSocket session has its own inbound message and byte limits. An
authenticated caller can have only one active turn per filter instance.
Optional metering works with any of the following choices.

| Configuration | Before sending a turn | After dispatch |
| --- | --- | --- |
| No quota or accounting policy | Apply local limits only | Record usage if metering is enabled |
| `quota.enabled: true` | PPE checks the caller's remaining Limitador allowance | PPE reports usage to Limitador, using `missing_usage_charge` for missing or zero usage |
| `accounting` with a ledger | Reserve units against tenant, project and caller budgets in one transaction | Settle with validated usage. Retain the reservation for review if usage is unknown |

Choose at most one budget authority per filter. Reconnecting resets socket
counters. It preserves the budget for the same authenticated caller, scope
and quota window in the configured shared service. A check followed by a
report cannot guarantee a reservation across concurrent replicas.

## Select storage independently

Build the filter without a database driver for a deployment that already
establishes a trusted identity before upgrade.

```sh
cargo build -p praxis-ai-proxy --features responses-websocket-filter
```

Omit the entire `accounting` block. The filter needs no database secret or
schema. The `usage-accounting` feature supplies the common policy and ledger
contract. Neither feature pulls in SQLx. The separate response-history store
has its own build options and can bring its own database dependencies.

For durable accounting, build with the optional driver.

```sh
cargo build -p praxis-ai-proxy --features responses-websocket-filter,usage-accounting-postgres
```

Select the backend under `accounting.policy` in each participating filter.
The following fragment shows the storage fields only. The linked examples
also specify the required identity, scope and budgets.

```yaml
accounting:
  policy:
    backend:
      type: postgres
      url_env: PRAXIS_USAGE_DATABASE_URL
```

Enabling the driver alone opens no connections. A configured policy binds
one backend at configuration time. The serving process checks the secret and
opens the pool at startup or on first access, whichever comes first. A missing driver, unknown type or ambiguous configuration
rejects the policy at startup. A missing secret or unreachable database denies
the charge at runtime. Configuration validation does not test connectivity.

The original `accounting.policy.postgres_url_env` form is accepted with
the same build flag. Use one form per policy. The `store-postgres` feature
only selects storage for response history.

## Provision external PostgreSQL

1. Have the database owner run [schema.sql](../../filters/src/usage_accounting/schema.sql)
   in an empty dedicated database or on the drained previous schema. Use a non-login schema owner with
   no superuser privileges. Apply the script with `psql -v ON_ERROR_STOP=1`.
   Stop all old writers before an upgrade. The transaction adds dispatch
   tracking and window boundaries without dropping history. Unresolved legacy
   reservations are treated as possibly sent. The script can be reapplied.
   Recheck all function grants before restarting writers.
2. Create separate runtime and human reviewer roles using your normal identity
   controls. Grant only the necessary privileges. The example role names
   assume a trusted deployment with shared administration of all its tenants.
   Use separate databases and credentials across independent trust domains.
3. Mount the connection URL as a secret named by `backend.url_env`. For TCP,
   require `sslmode=verify-full` and the appropriate trust root. An example URL
   is `postgres://usage_runtime@db.example.org/usage?sslmode=verify-full&sslrootcert=/etc/praxis/db/ca.pem`.
   An explicit Unix socket is also supported for isolated tests. Never put a
   password in the filter YAML. Rotate the secret by restarting the replicas.
4. Use the same writable primary, scope IDs and limits on all replicas. Each
   configured policy can open up to four connections. Database errors deny new
   admissions. Size the connection pool and monitor lock waits. Writes to one
   tenant serialize at the window row.
5. If replacing an earlier prototype, drain traffic and reconcile historical
   holds before switching at a budget boundary. An empty database starts new
   balances and has no previous retry keys. No automatic data import runs.

```sql
GRANT USAGE ON SCHEMA praxis_usage TO usage_runtime, usage_reviewer;
GRANT EXECUTE ON FUNCTION
  praxis_usage.admit(text,text,text,text,uuid,text,bigint,boolean,bigint,bigint[]),
  praxis_usage.begin_dispatch(text,text,bigint),
  praxis_usage.health(text,text),
  praxis_usage.observe(text,text,bigint,bigint),
  praxis_usage.reconcile(text,text,bigint) TO usage_runtime;
GRANT SELECT ON praxis_usage.operations, praxis_usage.balances, praxis_usage.audit,
  praxis_usage.review_required TO usage_reviewer;
GRANT EXECUTE ON FUNCTION
  praxis_usage.adjust(text,text,bigint,bigint,bigint,uuid,text) TO usage_reviewer;
```

Never grant the internal `finish` function, table writes, or the reviewer role
to Praxis. The runtime role is trusted to act on configured scopes within
this database. Back up operations, retry keys, audit events and balances as
one consistent snapshot. Retain them for the required billing and retry period.
The schema does not prune history.

## Authenticate before dispatch

Durable accounting requires downstream TLS. Bind each listener to a tenant,
project and permitted subjects. Use a dedicated route to an authorized backend.
A client header, message or query parameter cannot select the billing hierarchy.

- **Workload certificates** require `client_cert_mode: require` and a trusted
  client CA. Map the verified leaf fingerprint to one stable subject. Allow
  two fingerprints during rotation, then retire the old one and drain open
  sessions. Compute the fingerprint with
  `openssl x509 -in client.crt -outform DER | openssl dgst -sha256 -r | cut -d ' ' -f 1`.
- **Signed access tokens** use `identity.source: oidc` with the exact HTTPS
  issuer, API audience, role and two read-only file paths. Send one Bearer
  token with `typ=at+jwt`, `alg=RS256` and a unique signing `kid`. Required
  claims are `iss`, `aud`, `sub`, `iat`, `exp`, `jti`, `tenant`, `project` and
  an array of `roles`. An optional `nbf` must have passed. The listener
  validates issuer keys and scope before upgrade. The session keeps the
  verified identity and the information required to recheck it. The raw
  token stays out of the session state.
- **Previously verified claims** use `identity.source: claims` with
  `tenant_claim`, `project_claim` and an optional `role`. The authenticator
  must publish a trusted Praxis identity before the relevant hook. A filter
  that needs an HTTP body cannot authenticate a WebSocket upgrade. This mode
  relies on the external authenticator for identity lifecycle.

For OIDC, have a trusted deployment process publish the issuer's RSA signing
JWKS and revocations as atomic file replacements. The filter performs local
verification. It does not fetch discovery metadata or call introspection.
Use a dedicated RSA signing key set with `kid`, `kty`, `n` and `e`. Keep
both old and new keys until old tokens expire unless retiring a key urgently.
Each file is limited to 1 MiB. The revocation file must include all four fields.
Replace the example expiry with a short future UTC epoch timestamp on each refresh.

```json
{"issuer":"https://issuer.example.org","valid_until":1800000000,"jtis":["retired-token"],"subjects":[]}
```

A revoked ID or subject, expired token, retired key, unreadable file or stale
revocation snapshot denies access. The filter checks on admission and polls
live sessions every second, including during inference. Allow for publication
and file-read latency. On Unix the issuer shares parsed snapshots across
sockets for up to one second and checks file metadata before reuse. Atomic
replacement invalidates the cache. Expiry and revocations apply on every check.
Clients reconnect with a fresh token.

A filter accepts up to 4096 distinct subjects and 128 model names. The
principal key is the subject inside the configured tenant and project.
Use a separate project or tenant per issuer unless those issuers intentionally
share the same subject namespace. A reconnect has no effect on the balance.

## Connect to a provider

Use `cluster` to select a named top-level WSS endpoint with verified TLS,
the correct SNI and a cluster or deployment CA. Optional client certificates
come from the cluster. `outbound_filters` accepts a credential injection
chain. Praxis selects an endpoint and holds its lease until disconnect.
Praxis Core dials the resolved address, validates the certificate and sends
a new handshake for `/v1/responses` with the cluster's base path. It never
forwards client credentials or follows a redirect. The separate `upstream`
option accepts a trusted IPv4 loopback WebSocket peer only. The provider
and quota callouts receive the health registry of their pipeline generation.
After a reload a new connection uses the new configuration. Existing
connections retain their original cluster and credentials until disconnect.

## Enforce the budget

The following reservation, output ceiling and recovery rules apply to durable
accounting. PPE checks and reports usage separately, without reserving units.

Windows align to the Unix epoch using database time. Choose a duration from
1 to 31536000 seconds. The first admission fixes the tenant's duration and
each scope's ceiling for that window. Require positive integer charges with
subject ≤ project ≤ tenant. An admission must fit all three levels.

For a limit or duration change, drain old writers, wait for the active window
to end and enable the new policy on all replicas together. The first accepted
admission after rollover chooses the duration. A longer window starts no
earlier than the previous end and can have a short initial period before the
next aligned boundary. Settlements stay in the original bucket. Retries keep
their operation keys across windows. A conflicting duration or an existing
scope with a different ceiling rejects the whole admission. Restore a
consistent policy on every replica before retrying. A new project or subject
acquires its own ceiling on first use.

```json
{"type":"response.create","model":"example-model","input":"Summarize this case","event_id":"d6ca1665-3af1-4a9e-a006-7bb4bb675256"}
```

Supply a nonzero UUID in `event_id` for each new turn. Reuse it only when
retrying the same operation. Praxis keeps this key off the provider connection.
Each independent text turn reserves `reserve_tokens` before dispatch. Praxis
bounds prompt tokens by the UTF-8 byte count plus `input_overhead_tokens`.
Set this overhead to cover the provider's complete prompt template. Use only
byte-level tokenizers where this bound holds. Praxis rejects a turn with no
remaining output capacity and sets `max_output_tokens` to the remainder.

The relay counts streamed text bytes conservatively and checks repeated text
snapshots and usage totals before forwarding. It retires the stream on
inconsistent or excessive consumption. A byte ceiling can truncate ordinary
text early. If a correlated terminal exceeds the text limit, Praxis withholds
it and settles the independently validated token counts. A missing,
contradictory or excessive total leaves the reservation for review.

Verify that the provider honors the requested output maximum,
including hidden reasoning, and stops generation on disconnect. A proxy
cannot guarantee unobserved compute at a remote provider. Continuations,
multimodal inputs and provider-side tool loops are outside this text subset.

**Tool calls for future Kuadrant MCP Gateway integration** use the Praxis
classifier before any broker. Set `on_invalid` and `header_validation.mismatch`
to `reject`. Require a single nonzero `Idempotency-Key` UUID for `tools/call`.
The `accounting.tools` price map also serves as the allowlist. The classifier
authenticates the request once and applies the debit only after identity
and envelope checks succeed. A local identity denial consumes no retry key.
The caller's verified bearer token is stripped before forwarding. The admission
fee applies even if the upstream fails. Discovery and initialization require
authentication and carry no fee. This adapter handles HTTP classification.
It does not broker tools or tunnel them through WebSockets.

Reuse a UUID on retries. Accepted IDs remain unique within tenant, project,
subject and protocol across windows. Rejected admissions roll back every
balance. Accepted duplicates receive no cached result and cause no dispatch.

| Condition | Responses error | Tool HTTP status |
| --- | --- | --- |
| Missing operation ID | `operation_id_required` | 400 |
| Duplicate operation | `duplicate_operation` | 409 |
| Insufficient budget | `budget_exhausted` | 429 |
| Active window or ceiling conflict | `accounting_policy_conflict` | 503 |
| Storage failure | `accounting_unavailable` | 503 |

## Recover and review

A correlated terminal total is committed first, then applied once to the
original window before the terminal reaches the client. Before the first
provider write the filter durably marks dispatch as possible. A cancellation
before the send attempts an immediate zero settlement. An independent task
finishes any settlement already started when a socket closes.

The PostgreSQL driver retries a transient observation error up to three
times after 100, 300 and 900 ms, with a 12-second overall observation
deadline. It reuses the receipt and validated count. A lost acknowledgement
can be retried safely. Monitor `praxis_usage_observation_retries_total` and
`praxis_usage_settlement_errors_total`. An outage or process exit before
the first successful write can still require provider records for recovery.

Startup and subsequent recovery passes drain up to 128 observations or stale
holds per project per call. Workers skip locked rows. After five minutes an
unclaimed hold settles at zero with an `unused` audit event. If the write
could have started and no observation exists, the reservation stays charged
with an `expired` entry for review. This includes a crash immediately after
marking dispatch. Never replay inference to reconstruct missing usage.
A database operator can also schedule
`SELECT praxis_usage.reconcile('north','support');` when replicas are offline.

```sql
-- Active holds and observations awaiting settlement
SELECT id, tenant, project, operation_key, charged, pending, created_at
FROM praxis_usage.operations WHERE NOT final ORDER BY created_at;

-- Unresolved expirations leave this queue after a reviewed adjustment
SELECT * FROM praxis_usage.review_required ORDER BY recorded_at;
```

After verifying the provider record, sign in with an individual reviewer
login. Supply tenant, project, receipt, expected revision, corrected total,
a new adjustment UUID and a ticket reference. The following example assumes
receipt 42 is at revision 1 and 17 units were verified.

```sql
SELECT praxis_usage.adjust('north','support',42,1,17,
  'de32a870-2a11-472d-b621-646134242af6','BILL-782 provider reconciliation');
SELECT * FROM praxis_usage.audit WHERE operation_id = 42 ORDER BY revision;
```

An identical retry returns the same revision. Conflicting IDs, stale
revisions, unresolved operations and changes outside the reservation or
budget fail. Reviewers cannot edit prior audit events through these grants.
The audit records the database login, timestamp, reason and before/after
amounts. Keep prompts, credentials and tool arguments out of ticket notes.

## Verify against a disposable database

Run `make test-usage-accounting-features` without a database to check the
server dependency graph with and without the driver, including builds
without WebSockets.

Run `make test-usage-accounting-lean` to exercise WebSockets with no driver.
For the PostgreSQL suite, set `PRAXIS_USAGE_DATABASE_URL` to an empty disposable
database as its test administrator. Run
`bash tests/integration/usage-accounting.sh bootstrap` to check repeatable
schema installation and the role fixture, then `make test-usage-accounting`.
The Linux workflow runs both selections and checks specific test names.
Two child processes compete for the last reservation over TLS. The recovery fixture requires test-owner
access to simulate an abandoned hold and inspect the audit trail. Never use
production credentials. The target includes database races, restart recovery,
mTLS, signed tokens, key rotation, active revocation,
provider certificate checks, health changes across reloads, oversized final
snapshots, a lock exceeding the observation timeout, and tool calls
authenticated by certificate and signed bearer in the Praxis classifier for
future Kuadrant MCP Gateway integration. The tool test uses a fixture backend.

To check the grants separately, run the [role test](../../tests/integration/fixtures/usage-accounting-roles.sql)
as a test administrator in an isolated database with the schema installed
and no pre-existing example roles. It creates temporary role assignments
inside a transaction and rolls back its changes.

## Monitor and disable

The serving process probes active accounting policies immediately and waits
30 seconds between passes. It checks the writable connection, runtime functions
and grants, and reconciles idle projects. Embedded runtimes must schedule
`praxis_ai_filters::refresh_accounting()` themselves. No listener is added
by default. Set `PRAXIS_USAGE_READINESS_ADDR` to a private bind address such
as `127.0.0.1:9201` to enable `GET /ready`. Expect 503 until the first successful
pass and on failure, or 200 if all configured dependencies are ready.
Use the existing process liveness check separately. A stale readiness sample
cannot authorize an admission. Each durable charge requires a database commit.

Monitor `praxis_usage_ready`, `praxis_usage_max_pending` (the busiest project),
`praxis_usage_oldest_pending_seconds`, `praxis_usage_recovery_errors_total`,
`praxis_usage_settlement_errors_total` and `praxis_usage_policy_conflicts_total`.
Investigate a pending age beyond five minutes, failed settlement or policy drift.

Metering is independent of billing. Monitor `praxis_ws_turns_total`,
`praxis_ws_tokens_total`, `praxis_ws_turn_duration_seconds` and
`praxis_ws_export_dropped_total`. Optional traces and bounded JSONL exports
are best effort. The JSONL writer creates a private file exclusively. If the
name exists it creates a new UUID-suffixed sibling. Collect both patterns
and rotate files externally. A sink startup error disables that sink, logs a
warning and records an `open` loss when metrics are enabled. Reload after
correcting permissions. Only enable subject export to approved destinations.

The exported `quota_enabled`, `quota_charge_requested` and
`praxis_ws_quota_tokens_requested_total` describe PPE only. A false
`quota_enabled` can coexist with an enforced ledger budget. A metering
event has its own `event_id` for export deduplication. Use the ledger's
audit history for invoicing. Durable admissions add `operation_id` (the
retry UUID), `receipt_id` (the ledger operation row) and `accounting_state`
(the last phase observed by the filter). Within each ledger join `receipt_id`
to `audit.operation_id`, deduplicate by operation and revision, and include
subsequent adjustments. Reconcile from the audit table even when export
events are missing, duplicated or out of order.

## Disable one component

Drain the old listeners and reconcile their operations before a rollout.
Active sessions keep their original policy, credentials and leases. Retain
the external ledger and audit records for the agreed retention period.

| Keep | Configuration change | Build selection on `praxis-ai-proxy` |
| --- | --- | --- |
| Existing HTTP service only | Remove the `responses_websocket` entry, its dedicated listener or upgrade rule and all new accounting blocks. Leave unrelated routes and chains intact. | Default features |
| Tool accounting for future Kuadrant MCP Gateway integration | Remove the WebSocket filter and dedicated upgrade rule. Keep the classifier, identity policy and ledger. | `usage-accounting-postgres` |
| Local WebSocket limits, metering or PPE | Keep the filter and verified subject. Remove ledger policies and select a quota policy if required. | `responses-websocket-filter` plus the chosen authentication feature |

Remove only resources dedicated to the disabled policy. Shared credentials,
clusters and chains may still serve other filters. If a listener will stay
online, verify its replacement routing and authentication before removing
the upgrade handler. A pass-through upgrade has no per-message controls.

Validate the new configuration with the target binary before routing
traffic. An unavailable filter or backend should fail configuration validation.
Do not leave an accounting policy configured when its driver is absent.
Omit `PRAXIS_USAGE_READINESS_ADDR` after the last durable policy is removed.
A rollback restores the matching binary and configuration together.
