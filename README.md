<img width="1200" height="400" alt="praxis-ai-banner" src="https://github.com/user-attachments/assets/2696dc84-22ad-4a34-81d8-962f7ace86c0" />

[![Tests](https://github.com/praxis-proxy/ai/actions/workflows/tests.yaml/badge.svg)](https://github.com/praxis-proxy/ai/actions/workflows/tests.yaml)
[![Coverage: ≥95%](https://img.shields.io/badge/Coverage-≥95%25-brightgreen.svg)](https://github.com/praxis-proxy/ai/actions/workflows/coverage.yaml)
[![MSRV: 1.96](https://img.shields.io/badge/MSRV-1.96-brightgreen.svg)](https://blog.rust-lang.org/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![FOSSA Status](https://app.fossa.com/api/projects/git%2Bgithub.com%2Fpraxis-proxy%2Fai.svg?type=shield)](https://app.fossa.com/projects/git%2Bgithub.com%2Fpraxis-proxy%2Fai?ref=badge_shield)

**Praxis AI is an AI gateway built on
[Praxis](https://github.com/praxis-proxy/praxis).** It brings provider-aware
routing, protocol translation, stateful OpenAI APIs, and agent traffic into a
configurable proxy. Clients keep their API shape while the gateway selects
backends and applies policy.

<!-- Dynamic badge queries select index 0 (Conversations) in each report section.
     Keep these queries aligned if the generated report area order changes. -->
[![OpenAI Conversations routes](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2Fpraxis-proxy%2Fai%2Fmain%2Fdocs%2Fconformance%2Fopenai-conformance-report.json&query=%24.capability_coverage.by_area%5B0%5D.coverage_percent&label=OpenAI+Conversations+routes&color=blue&suffix=%25)](docs/conformance/README.md#reading-the-report)
[![OpenAI Conversations contracts](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2Fpraxis-proxy%2Fai%2Fmain%2Fdocs%2Fconformance%2Fopenai-conformance-report.json&query=%24.owned_contract_conformance.areas%5B0%5D.operation_contracts.exact_percent&label=OpenAI+Conversations+contracts&color=blue&suffix=%25)](docs/conformance/README.md#reading-the-report)
[![OpenAI Conversations runtime](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2Fpraxis-proxy%2Fai%2Fmain%2Fdocs%2Fconformance%2Fopenai-conformance-report.json&query=%24.runtime_verification.areas%5B0%5D.status&label=OpenAI+Conversations+runtime&color=blue)](docs/conformance/README.md#reading-the-report)

Conversations badges reflect the checked-in conformance report on `main`: route
coverage, exact owned contracts after documented upstream-spec exceptions, and
focused runtime verification against the pinned OpenAI reference. Authentication
is deployment-owned. See the [conformance scope and evidence](docs/conformance/README.md).

[![OpenAI Responses persistence](docs/conformance/badges/responses-persistence.svg)](docs/conformance/README.md#responses-state-verification)
[![OpenAI Responses rehydration](docs/conformance/badges/responses-rehydration.svg)](docs/conformance/README.md#responses-state-verification)
[![OpenAI Responses lifecycle](docs/conformance/badges/responses-lifecycle.svg)](docs/conformance/README.md#responses-state-verification)

Responses badges track focused checks of Praxis-owned persistence, rehydration,
and stored-response lifecycle behavior in the native Responses pipeline. The
backend (such as vLLM) owns generation compatibility. See the
[state conformance boundary](docs/conformance/openai-responses-state-conformance.md).

See the [Responses support and qualification table](docs/conformance/openai-responses-state-conformance.md#responses-support-and-qualification) for state parameters, SDK versions, and the native and translated vLLM test lanes.

For verified CLI edits, permission modes and compaction outcomes by model and API route, see [Coding harness compatibility](docs/conformance/coding-harness-compatibility.md).

## What can it do?

- **Control usage inside a session.** The opt-in
  [Responses WebSocket filter](docs/filters/control/responses_websocket.md)
  checks each text turn, supports signed access tokens and opens verified
  WSS connections through named clusters. Build with
  `responses-websocket-filter` for metering and ingress limits. Add
  `usage-accounting-postgres` for durable budgets across replicas.
  [Tool accounting](docs/operations/usage-accounting.md) prepares the Praxis
  classifier for future Kuadrant MCP Gateway integration.
  See the [request flow](examples/README.md#managed-responses-websockets)
  and [how to disable individual components](docs/operations/usage-accounting.md#disable-one-component).
- **Route by what a request contains.** Classify OpenAI Responses, Chat
  Completions, and Anthropic Messages traffic; select backends by API format,
  model, or MCP tool name. See the
  [unified gateway](examples/configs/anthropic/unified-gateway.yaml) and
  [intelligent routing](examples/configs/intelligent-route-all-capabilities.yaml)
  examples.
- **Proxy or translate provider APIs.** Forward native provider traffic or
  serve Anthropic Messages and OpenAI Responses clients from Chat
  Completions-compatible backends, including streaming responses. See the
  [Anthropic](examples/configs/anthropic/messages-to-openai.yaml)
  and [Responses](examples/configs/openai/responses/codex-http-chat-translation.yaml)
  examples.
- **Reach managed cloud models.** Adapt OpenAI Chat Completions traffic to the
  managed-provider wire formats of Azure OpenAI, AWS Bedrock Converse, and
  Google Vertex AI Gemini — streaming included — and authenticate each upstream
  with AWS SigV4, Entra ID, or Google ADC. See the
  [Azure](examples/configs/azure/chat-completions-to-openai.yaml),
  [Bedrock](examples/configs/bedrock/chat-completions-to-converse.yaml), and
  [Vertex](examples/configs/vertex/chat-completions-to-gemini.yaml) examples.
- **Code harness support.** Run Codex through OpenAI Responses, Claude Code
  through Anthropic Messages, and OpenCode and pi through Chat Completions. The
  [coding client guide](docs/developing/cli-vllm-through-praxis.md) shows each
  client reaching native vLLM endpoints or Chat Completions through translation,
  and the [OpenShell guide](docs/developing/openshell-cli-vllm-through-praxis.md)
  runs the same clients inside NVIDIA OpenShell sandboxes.
- **Manage OpenAI response state.** Persist and rehydrate Responses history,
  serve Conversations endpoints locally, and use PostgreSQL or SQLite for
  storage. Fully supports both OpenAI Python SDK 2.x and 3.x client versions. See the [response store guide](docs/architecture/response-store.md)
  and [Conversations example](examples/configs/openai/conversations/conversations.yaml).
- **Connect tools and agents.** Run Responses tool loops with MCP, web search,
  and file search; route stateless MCP calls and A2A task follow-ups. See the
  [agentic Responses](examples/configs/openai/responses/full-flow-agentic.yaml),
  [MCP broker](examples/configs/mcp-stateless-broker.yaml), and
  [A2A routing](examples/configs/a2a-task-routing.yaml) examples.
- **Apply policy and control cost.** Inject upstream credentials, enrich
  prompts, call external guardrails, enforce token rate limits and ceilings,
  expose token usage, and report metering data. See the
  [token rate limit](examples/configs/token-rate-limit.yaml) and
  [external metering](examples/configs/external-metering.yaml) examples, and the
  [feature overview](docs/features.md) for the full list.
- **Extend the pipeline** with custom Rust filters built on Praxis's
  `HttpFilter` interface.

See the [complete feature overview](docs/features.md) and
[filter reference](docs/filters/README.md) for the full list.

## Architecture

Clients keep their provider-native protocols while Praxis AI classifies,
transforms, and routes traffic through one policy-driven gateway.

![Codex and other OpenAI clients, Claude Code and other Anthropic clients, and MCP and A2A traffic flow through Praxis AI to inference and agent backends, with side services for tools, storage, guardrails, and metering](assets/praxis-ai-architecture.svg)

### Praxis AI and Praxis

[Praxis][praxis-proxy/praxis] supplies the proxy runtime, listeners, TLS, load
balancing, and filter framework. Praxis AI packages the AI-specific filters
and server on top of it. Keeping them in separate repositories lets the AI
integrations evolve independently while Praxis remains useful for general
proxy workloads. See our [conventions] for the project structure and
development practices.

[praxis-proxy/praxis]:https://github.com/praxis-proxy/praxis
[conventions]:https://github.com/praxis-proxy/conventions

## Quick start

The fastest path is the published container image. The
[Quickstart](docs/getting-started/quickstart.md) runs `ghcr.io/praxis-proxy/ai`
with a minimal configuration and forwards a first OpenAI Responses request.

To build from source instead, build and start the gateway with its built-in
configuration:

```console
make release
./target/release/praxis-ai
```

`make release` and `cargo build -p praxis-ai-proxy` build `full`, which excludes
experimental Responses, Conversations, and the agentic loop. Opt in with
`--features openai-all,store-sqlite` to run their examples; see
[Cargo features](docs/features.md#cargo-features).

Then check that it is running:

```console
curl http://127.0.0.1:8080/
```

```json
{"status": "ok", "server": "praxis-ai"}
```

Ready to connect a backend? Follow [Build from source](docs/getting-started/build-from-source.md), or
choose from the [example configurations](examples/README.md) for OpenAI,
Anthropic, MCP, A2A, routing, guardrails, token usage, and more.

## Learn your way around

| If you want to… | Start here |
| --- | --- |
| Run Praxis AI locally | [Quickstart](docs/getting-started/quickstart.md) |
| Choose an API and provider | [Choose a client and provider](docs/getting-started/choose-client-and-provider.md) |
| Follow a task guide | [Guides](docs/guides/README.md) |
| Browse supported capabilities | [Capability overview](docs/filters/README.md) |
| Configure a filter | [Generated filter reference](docs/filters/reference.md) |
| Deploy or troubleshoot | [Operations guide](docs/operations/README.md) |
| Understand the design | [Architecture docs](docs/README.md#concepts-and-architecture) |
| Build or test the workspace | [Development guide](docs/developing/getting-started.md) |
| Add a new filter | [Adding filters](docs/developing/adding-filters.md) |

Praxis AI handles the AI-specific layer. For listeners, TLS, load balancing,
rate limiting, health checks, and other core proxy features, visit the
[Praxis repository](https://github.com/praxis-proxy/praxis).

> [!IMPORTANT]
> Praxis AI is alpha software. APIs, configuration, and operational
> behavior may change before `v1.0.0`. See the [security policy]
> for the supported release line.

Released container images are available from
[`ghcr.io/praxis-proxy/ai`][container images]. Source builds and local
development instructions are in the [development guide].

```console
docker pull ghcr.io/praxis-proxy/ai:latest
```

Podman can pull the same OCI image. See the [quickstart] to run it
and the [release documentation] for image contents and tagging. An image
with the experimental OpenAI Responses filters and SQLite and PostgreSQL
stores is published with an `-experimental` suffix (for example
`nightly-experimental`). A FIPS 140-3
build for Red Hat Enterprise Linux hosts is published under the same tags
with a `-fips` suffix (for example `latest-fips`); see
[FIPS 140-3](docs/operations/fips.md).

## Contributing

Contributions are welcome, from bug reports and documentation fixes to new
filters and protocol support. Before opening a pull request, please read the
[contributing guide](CONTRIBUTING.md) and
[development setup](docs/developing/getting-started.md).

For larger changes, open a [feature request] and follow the
[proposal process](https://github.com/praxis-proxy/enhancements) so we can shape the idea together.

[Open an issue][issues] · [Request a feature][feature request] ·
[Open a pull request][pull requests]

[issues]: https://github.com/praxis-proxy/ai/issues/new
[pull requests]: https://github.com/praxis-proxy/ai/compare
[container images]: https://github.com/praxis-proxy/ai/pkgs/container/ai
[development guide]: docs/developing/getting-started.md
[feature request]: https://github.com/praxis-proxy/ai/issues/new?template=feature-request.yml
[quickstart]: docs/getting-started/quickstart.md
[release documentation]: docs/developing/release.md
[security policy]: .github/SECURITY.md

## Community

Read [GOVERNANCE.md](GOVERNANCE.md) to see how our community works.

Feel free to join our [discussion forums] to ask questions or share ideas.

Or please join us in our Slack channel on [CNCF Slack]: [#praxis] channel

Check the [CNCF Praxis Calendar] to see our community calls and other online
meetups.

[discussion forums]:https://github.com/praxis-proxy/praxis/discussions
[#praxis]:https://cloud-native.slack.com/archives/C0BK0RSP5RC
[CNCF Praxis Calendar]:https://app.lfx.dev/projects/praxis/calendar

## License

Apache 2.0

[![FOSSA Status](https://app.fossa.com/api/projects/git%2Bgithub.com%2Fpraxis-proxy%2Fai.svg?type=large)](https://app.fossa.com/projects/git%2Bgithub.com%2Fpraxis-proxy%2Fai?ref=badge_large)
