# Coding harness compatibility

Can a developer edit a file through Praxis on a self-hosted model? The November 25, 2026 upstream nightly ran these clients against vLLM on an NVIDIA A10G. Each result below applies to the client, route, configuration and Praxis build identified on its card. [GPU run 45546536176][run] · [Tested Praxis build 55e32ba][build]

| Harness | Client API | Native vLLM route | Translated vLLM route |
| --- | --- | --- | --- |
| [Codex CLI 0.170.0](#codex-cli) | Responses over HTTP/SSE | Verified file edit | Verified file edit via Chat Completions |
| [Claude Code 2.1.278](#claude-code) | Anthropic Messages | Edits in acceptEdits and auto mode | Same two modes via Chat Completions |

**Reading a result.** **Supported** means the recorded configuration passed a real-client GPU or release-cluster scenario for that capability. **Supported with limitations** means it passed within the stated boundary. **Not supported** requires an observed failure on that configuration. **Not validated** means the cited evidence leaves the outcome open. The GPU run used the CLIs directly. OpenShell deployment remains unvalidated.

## Codex CLI

**Tested configuration.** The two Codex edit scenarios and the native compaction scenario used a custom Responses provider over HTTP/SSE with full-access sandbox mode and `web_search = "disabled"`. Both edit scenarios selected Codex's `gpt-5.5` tool catalog and rewrote the inference model to `Qwen/Qwen3-8B` (served as `qwen3-8b`). vLLM 0.32.0 used the `hermes` tool parser and `deepseek_r1` reasoning parser on EC2 g5.xlarge. The report records the image digest and no resolved weights revision. The gateway runs `openai_stream_events` ahead of `openai_client_tool_compat`. See the tested [native configuration][codex-native], [translated configuration][codex-chat] and [run artifact][run] for the ordered filter chains and runtime overrides.

| Developer capability | Native Responses | Responses → Chat | What the CLI demonstrated or what remains open |
| --- | --- | --- | --- |
| Start a session and receive a usable tool call | Supported | Supported | The pinned CLI starts the edit with its grammar-based patch tool. Exhaustive first-request coverage of namespace, shell, and tool search declarations together is unvalidated. |
| Apply a patch, send the tool result and run a shell verifier | Supported | Supported | Codex created the exact expected file, sent the patch output through Praxis and verified the workspace. This exercises a client-owned tool loop. |
| Replay full history with `store:false`; obey developer instructions across turns | Not validated | Not validated | The edit includes multiple exchanges. Independent assertions on replayed history and instruction retention are needed for these claims. |
| Return reasoning usage on an edit | Supported | Not validated | The native edit requires positive reasoning-token usage on a completed turn. |
| Trigger client self-compaction | Supported | Not validated | The observer saw the client's inline summarization request cross Praxis. |
| Continue sending requests after compaction | Supported | Not validated | Native requires continued traffic with compacted history. |
| Finish and verify the task after compaction | Not validated | Not validated | On this Qwen3-8B nightly the native test permits skipping the final file and verifier assertions. |
| Use stored continuation with `previous_response_id` | Not validated | Not validated | The [Responses parameter table](openai-responses-state-conformance.md#responses-support-and-qualification) covers gateway storage and SDK evidence. |
| Invoke a developer-configured MCP tool | Not validated | Not validated | A deterministic test runs the repository's pinned Codex CLI (`tests/integration/fixtures/codex-cli/pin.toml`, distinct from the 0.170.0 GPU run card above) against a local Streamable HTTP MCP server through `openai_client_tool_compat`. It asserts the CLI's own `tool_search` discovery, the lowered `mcp__{server}` namespace member on the backend wire, and the returned marker in both the backend conversation and a completed client turn. The backend is scripted and no model is involved, so this qualifies the client and gateway contract rather than a GPU configuration. |
| Edit inside OpenShell | Not validated | Not validated | A deterministic test asserts a real sandbox file edit and verifier output with a scripted backend, qualifying the sandbox transport rather than a GPU configuration ([guide](../developing/openshell-cli-vllm-through-praxis.md#reproduce-a-sandboxed-codex-edit-without-a-model)). |
| Hosted web search from Codex | Supported | Supported | The [November 26 GPU run](https://github.com/praxis-proxy/ai/actions/runs/45806924447) completed authenticated Tavily searches on both routes. Each CLI answer cited an exact returned source URL. Native enables native_tool_compat. Search uses read-only sandbox mode and live web search. |
| Image input or WebSocket sessions | Not validated | Not validated | The edit used text and HTTP. The vision workflow exercises SDK image input. |

## Claude Code

**Tested configuration.** The pinned Linux CLI ran directly on the GPU runner against the same Qwen checkpoint and vLLM 0.32.0 image version. Claude used `hermes` for tool calls and `qwen3` for reasoning. The weights revision was unspecified. Both routes accept Messages at the gateway. The [pin manifest][claude-pin] records the executable, image digest, launch flags and chat template settings. See the tested [native Messages configuration][claude-native] and [Messages-to-Chat configuration][claude-chat].

| Developer capability | Native Messages | Messages → Chat | What the CLI demonstrated or what remains open |
| --- | --- | --- | --- |
| Complete the coding task in acceptEdits mode | Supported | Supported | Both edit scenarios completed under the deterministic permission mode. |
| Complete the coding task in auto mode | Supported | Supported | Both client-initiated auto-mode scenarios completed. |
| Finish read-only planning | Supported | Not validated | The native scenario requires convergence and keeps reasoning-channel text out of the visible answer. |
| Trigger client self-compaction | Supported | Not validated | The CLI emitted its auto-compaction boundary. A successful pre-compaction read carrying the marker traversed Praxis. |
| Make a tool call after compaction | Not validated | Not validated | On Qwen3-8B the test checks ordering if the model emits a call; a missing call is an expected limitation. The report does not establish it occurred in this run. |
| Complete the task after compaction | Not validated | Not validated | The Qwen3-8B scenario permits skipping the post-compaction file verification. |
| Resolve built-in WebSearch and deliver a usable final answer | Not validated | Supported with limitations | The managed Tavily scenario checks any observed exchange and tool suppression. Qwen3-8B can omit the call or finish without a usable answer. |
| Enforce a total-token limit | Not validated | Not validated | Requires a Claude session whose input plus output usage triggers the configured limit. |
| Start with the default tools and MCP configuration, then edit | Not validated | Not validated | The GPU scenarios pass `--tools` and `--strict-mcp-config`. The shipped-defaults test's first request matches the pinned inventory, and its edit completes on both routes. |
| Load a deferred tool through ToolSearch | Not validated | Not validated | In the shipped-defaults test, native forwards the `tool_reference` result unchanged. On Chat, the CLI stops using tool search after the first response and declares every deferred tool in full, so the call still completes. |
| Authenticate with an API key (`x-api-key`) | Supported | Supported | Every GPU scenario sends `ANTHROPIC_API_KEY` with the gateway's Basic credential in `ANTHROPIC_CUSTOM_HEADERS`. Praxis strips both and injects the backend token. |
| Authenticate with a bearer token (`ANTHROPIC_AUTH_TOKEN`) | Not supported | Not supported | The CLI's `Authorization: Bearer` replaces the Basic gateway credential, so `basic_auth` returns 401 before the backend. By default the CLI retries ten times before failing. |
| Handle provider beta headers | Not validated | Not validated | The CLI sends the eight `anthropic-beta` values in the pin manifest. In the shipped-defaults test both routes forward them unchanged; Chat removes only `anthropic-version`. vLLM's response to them is unrecorded. |

**Shipped-defaults test.** The fixture-pinned Claude Code 2.1.337, distinct from the 2.1.278 GPU run card above, runs without `--tools`, `--strict-mcp-config` or `--mcp-config` through both examples against a scripted backend. The `test-integration` job runs [`claude_code_defaults.rs`](../../tests/integration/tests/suite/claude_code_defaults.rs) on every change. It qualifies the client and gateway contract, not a model.

## Faults, accounting and deployment

A deterministic fault test can supplement a qualified configuration when it uses a pinned CLI, names the gateway build it ran against, and observes the client-visible outcome.

### Codex turn termination, provider errors and accounting

The fixture-pinned Codex CLI 0.174.0 runs against a scripted provider through the [current native configuration][codex-native-current], with `token_count` and `token_usage_metrics` added. That CLI and gateway build differ from the 0.170.0 GPU baseline above. Accounting is the per-tenant `praxis_ai_tokens_total` counter. The idle-stream scenario additionally sets `openai_stream_events: timeout_secs: 1`; every other scenario keeps the example default. The `codex-http` CI job runs these scenarios on every change in [`codex_faults.rs`](../../tests/integration/tests/suite/codex_faults.rs).

| Turn | Native Responses: what Codex shows | Gateway-metered usage |
| --- | --- | --- |
| Completed | Exit 0, `turn.completed` with the provider's usage | Equals the usage on `response.completed` |
| HTTP 400 `context_length_exceeded` | Exit 1, `turn.failed` with Codex's context-window message, no retry | None; the provider reported no usage |
| HTTP 404 `model_not_found` | Exit 1, `turn.failed` with the provider message, no retry | None |
| HTTP 429 `insufficient_quota` | Exit 1, `turn.failed` with Codex's quota message, no retry | None |
| `response.failed` with `context_length_exceeded` | Exit 1, `turn.failed` with Codex's context-window message, no retry | Equals the usage on `response.failed` |
| HTTP 503 provider error | Exit 1 within 60 seconds, `turn.failed` with the provider status and message, after six stream attempts of five request attempts each | None; the provider reported no usage |
| Truncated stream, no terminal event | Exit 1 within 60 seconds, `turn.failed` with the CLI's transport error, after six requests | None; the provider reported no usage |
| Idle stream past `timeout_secs` | Exit 1 within 30 seconds, `turn.failed` with the CLI's stream-closed message, after six requests | None; the provider reported no usage |
| Interrupted with SIGINT mid-stream | Exit 1 within 5 seconds, no terminal turn event | None; the provider never reported usage |

Codex reports its own transport wording for both terminated streams instead of the incomplete-stream message `openai_stream_events` records.

**Responses → Chat:** Not supported for provider errors on streaming requests, which Codex always sends. The client receives the provider body followed by a second error document, so Codex cannot read the code. It reports context-length and quota errors as generic failures and retries a missing model five times ([#1905](https://github.com/praxis-proxy/ai/issues/1905)).

### Other fault and deployment outcomes

These outcomes are **Not validated** for either client, except where the Codex table above records a result.

| Capability | Evidence needed |
| --- | --- |
| Failed stream or provider error | Codex native covers 5xx and truncated streams in the table above. Remaining: every case for Claude Code. |
| Idle stream | Codex native covers the configured stream timeout in the table above. Remaining: Claude Code. |
| Usage accounting | Codex native is covered above. Remaining: Claude Code, and the translated routes once their provider errors parse. |
| Oversized requests | Exceed the configured body limit and capture the error the CLI receives. |
| Guardrails and isolation | Exercise allow, block and guardrail failure; check that separate API keys cannot retrieve each other's stored responses. |
| Release and version drift | Run the pinned CLI and checkpoint against the Praxis release build, record direct and OpenShell results separately, and track latest-stable CLI runs separately from pinned results. |

## Read the evidence for your build

The [upstream run][run] publishes qualification.json. Inspect the individual cases under suites.codex_acceptance and suites.claude_acceptance. Case capabilities and provenance identify the executable version, model, parsers, image and gateway filters for each Codex and Claude Code scenario. Runs that predate case capabilities, or that recorded a harness case without its ordered gateway filter list, cannot show a verified row; use the [Codex][codex-pin] and [Claude Code][claude-pin] pins at the tested commit for those. For a Praxis release, use its attached support-report.md and support-report.json and check the live-validation commit. The [qualification guide](../developing/vllm-qualification.md) explains ancestor evidence; the [GPU inventory](../developing/gpu-nightly-suite.md) covers OpenCode, pi and SDK lanes.

[run]: https://github.com/praxis-proxy/ai/actions/runs/45546536176
[build]: https://github.com/praxis-proxy/ai/tree/55e32bae0ed0f6e4b7e1a8cf38a8ad033be9ac19
[claude-pin]: https://github.com/praxis-proxy/ai/blob/55e32bae0ed0f6e4b7e1a8cf38a8ad033be9ac19/tests/integration/fixtures/claude-code-cli/pin.toml
[codex-pin]: https://github.com/praxis-proxy/ai/blob/55e32bae0ed0f6e4b7e1a8cf38a8ad033be9ac19/tests/integration/fixtures/codex-cli/pin.toml
[codex-native]: https://github.com/praxis-proxy/ai/blob/55e32bae0ed0f6e4b7e1a8cf38a8ad033be9ac19/examples/configs/openai/responses/client-tool-compat.yaml
[codex-native-current]: https://github.com/praxis-proxy/ai/blob/main/examples/configs/openai/responses/client-tool-compat.yaml
[codex-chat]: https://github.com/praxis-proxy/ai/blob/55e32bae0ed0f6e4b7e1a8cf38a8ad033be9ac19/examples/configs/openai/responses/client-tool-compat-chat-completions.yaml
[claude-native]: https://github.com/praxis-proxy/ai/blob/55e32bae0ed0f6e4b7e1a8cf38a8ad033be9ac19/examples/configs/anthropic/messages-native-vllm.yaml
[claude-chat]: https://github.com/praxis-proxy/ai/blob/55e32bae0ed0f6e4b7e1a8cf38a8ad033be9ac19/examples/configs/anthropic/messages-to-openai-vllm.yaml
