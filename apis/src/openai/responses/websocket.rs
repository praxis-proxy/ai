// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Transport adapter for one Responses operation at a time.

use std::{
    borrow::Cow,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use http::{HeaderMap, HeaderValue, Method, Uri, header};
use praxis_ai_store::validate_component;
use praxis_filter::{
    CalloutOutcome, CalloutResponse, FilterAction, FilterError, HttpFilter, HttpFilterContext,
    OutboundHttpRequirements, Rejection, StreamingResponseBody, SubRequest,
    managed_websocket::{
        ManagedWebSocketApplication, ManagedWebSocketContext, ManagedWebSocketDecision, ManagedWebSocketIo,
        ManagedWebSocketMessage, SessionClosed,
    },
    parse_filter_config,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, value::RawValue};

use crate::{
    is_event_stream_content_type,
    model_field::{DUPLICATE_MODEL_MESSAGE, RawObject},
    openai::sse::{SseFrame, SseFrameParser},
};

/// The public Responses endpoint and synthetic POST target.
const PATH: &str = "/v1/responses";
/// Match Core's downstream WebSocket message limit.
const MAX_MESSAGE_BYTES: usize = 1 << 20;
/// Bound the filtered callout output independently of the single-event ceiling.
const MAX_RESPONSE_BYTES: usize = 32 << 20;

/// Managed Responses endpoint settings.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    /// Tenant assigned to callers authenticated by this listener.
    tenant_id: String,
    /// Stable identifier for the listener's authentication domain.
    issuer: String,
    /// Maximum lifetime of an upgraded session.
    #[serde(default = "default_session_timeout_secs")]
    session_timeout_secs: u64,
    /// Maximum lifetime of one turn, including delivery to the client.
    #[serde(default = "default_turn_timeout_secs")]
    turn_timeout_secs: u64,
}

/// Default and maximum session lifetime in seconds.
const fn default_session_timeout_secs() -> u64 {
    3600
}

/// Default and maximum turn lifetime in seconds.
const fn default_turn_timeout_secs() -> u64 {
    300
}

/// Claim authenticated WebSocket upgrades on `/v1/responses` and submit
/// each `response.create` through a configured streaming HTTP filter chain.
///
/// Install this filter at the listener's top level after authentication.
/// The outbound chain begins with `state_owner` in `authenticated` mode
/// using the same tenant and issuer, then applies the HTTP Responses filters
/// and any per-operation authorization before selecting an inference cluster.
/// The filter reserves GET on this path for SDK clients and rejects requests
/// carrying `Origin`. Use a listener without this filter for transparent
/// WebSocket forwarding.
///
/// Send `store: false` for each turn. The managed callout pipeline has no
/// access to the listener's Responses store.
///
/// Each message or SSE event is bounded to 1 MiB and filtered inference
/// output to 32 MiB. Core also enforces WebSocket idle and write deadlines.
///
/// # YAML configuration
///
/// ```yaml
/// filter: openai_responses_websocket
/// tenant_id: team-a
/// issuer: urn:example:gateway
/// outbound_chain: responses-inference
/// session_timeout_secs: 3600
/// turn_timeout_secs: 300
/// ```
pub struct ResponsesWebSocketFilter {
    /// Deadlines given to each accepted application.
    limits: SessionLimits,
}

impl ResponsesWebSocketFilter {
    /// Build a managed Responses endpoint.
    ///
    /// # Errors
    ///
    /// Returns an error if the identity namespace or a timeout is invalid.
    pub fn from_config(value: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        let config: Config = parse_filter_config("openai_responses_websocket", value)?;
        if !(1..=default_session_timeout_secs()).contains(&config.session_timeout_secs)
            || !(1..=default_turn_timeout_secs()).contains(&config.turn_timeout_secs)
        {
            return Err("openai_responses_websocket: session timeout must be 1–3600s and turn timeout 1–300s".into());
        }
        validate_component("tenant", &config.tenant_id)?;
        validate_component("issuer", &config.issuer)?;
        Ok(Box::new(Self {
            limits: SessionLimits {
                session: Duration::from_secs(config.session_timeout_secs),
                turn: Duration::from_secs(config.turn_timeout_secs),
            },
        }))
    }
}

#[async_trait]
impl HttpFilter for ResponsesWebSocketFilter {
    fn name(&self) -> &'static str {
        "openai_responses_websocket"
    }

    fn outbound_http_requirements(&self) -> Option<OutboundHttpRequirements> {
        Some(OutboundHttpRequirements {
            caller_stages_destination: false,
            requires_streaming: true,
        })
    }

    fn can_claim_managed_websocket(&self) -> bool {
        true
    }

    fn managed_websocket_path(&self) -> Option<&str> {
        Some(PATH)
    }

    fn runs_request_head(&self) -> bool {
        true
    }

    async fn on_request_head(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        if ctx.request.method == Method::GET
            && ctx.request.uri.path() == PATH
            && ctx.request.headers.contains_key(header::ORIGIN)
        {
            return Ok(FilterAction::Reject(Rejection::status(403)));
        }
        Ok(FilterAction::Continue)
    }

    async fn on_request(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        if ctx.request.method == Method::GET && ctx.request.uri.path() == PATH && ctx.outbound_http().is_none() {
            return Ok(FilterAction::Reject(Rejection::status(503)));
        }
        Ok(FilterAction::Continue)
    }

    async fn on_managed_websocket(&self, context: &ManagedWebSocketContext) -> ManagedWebSocketDecision {
        if context
            .identity()
            .is_none_or(|identity| validate_component("subject", identity.subject_id()).is_err())
        {
            return ManagedWebSocketDecision::Reject(Rejection::status(403));
        }
        if context.target().query().is_some() {
            return ManagedWebSocketDecision::Reject(Rejection::status(400));
        }
        ManagedWebSocketDecision::Claim(Box::new(self.limits))
    }
}

#[derive(Clone, Copy)]
/// Bounds shared by turns on one admitted socket.
struct SessionLimits {
    /// Absolute session lifetime.
    session: Duration,
    /// End-to-end timeout per HTTP exchange.
    turn: Duration,
}

#[async_trait]
impl ManagedWebSocketApplication for SessionLimits {
    async fn run(
        self: Box<Self>,
        context: ManagedWebSocketContext,
        io: &mut dyn ManagedWebSocketIo,
    ) -> Result<(), FilterError> {
        let expires = Instant::now() + self.session;
        loop {
            let message = tokio::select! {
                biased;
                () = context.closed() => return Ok(()),
                () = tokio::time::sleep_until(expires.into()) => return Ok(()),
                message = io.receive() => message?,
            };
            let Some(message) = message else { return Ok(()) };
            let deadline = expires.min(Instant::now() + self.turn);
            let result = match create_request(message) {
                Ok(request) => Box::pin(run_turn(&context, io, request, deadline)).await,
                Err(error) => Err(error),
            };
            match result {
                Ok(()) => {},
                Err(TurnError::Closed) => return Ok(()),
                Err(error) => {
                    let deadline = error.write_deadline(deadline, expires);
                    if write_terminal(&context, io, error.into_message(), deadline)
                        .await
                        .is_err()
                    {
                        return Ok(());
                    }
                },
            }
        }
    }
}

/// The immutable session identity is projected into the synthetic POST by Core.
/// Construct the request head here so client JSON cannot supply identity headers,
/// a destination, or a method.
#[expect(
    clippy::too_many_lines,
    reason = "validate and adapt the command in one ownership boundary"
)]
fn create_request(message: ManagedWebSocketMessage) -> Result<SubRequest, TurnError> {
    let ManagedWebSocketMessage::Text(text) = message else {
        return Err(TurnError::Invalid("Send a JSON text message."));
    };
    if text.len() > MAX_MESSAGE_BYTES {
        return Err(TurnError::Invalid("Send a smaller response.create message."));
    }
    let RawObject {
        fields: mut body,
        duplicate_model,
    } = serde_json::from_str(&text)
        .map_err(|_error| TurnError::Invalid("Send a JSON object with type response.create."))?;
    let kind = body
        .remove("type")
        .and_then(|value| serde_json::from_str::<String>(value.get()).ok());
    if kind.as_deref() != Some("response.create") {
        return Err(TurnError::Invalid("This connection supports response.create."));
    }
    if let Some(lane) = body.remove("stream_id") {
        let id = serde_json::from_str::<String>(lane.get())
            .map_err(|_error| TurnError::Invalid("Omit stream_id for an independent turn."))?;
        if id.is_empty()
            || id.len() > 256
            || !id
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b"_.-".contains(&byte))
        {
            return Err(TurnError::Invalid("Omit stream_id for an independent turn."));
        }
        return Err(TurnError::LaneRejected { id, duplicate_model });
    }
    if duplicate_model {
        return Err(TurnError::Invalid(DUPLICATE_MODEL_MESSAGE));
    }
    if ["stream", "background"].iter().any(|key| body.contains_key(*key)) {
        return Err(TurnError::Invalid(
            "Omit stream and background from response.create messages.",
        ));
    }
    if ["previous_response_id", "conversation"]
        .iter()
        .any(|key| body.remove(*key).is_some_and(|value| value.get() != "null"))
        || body.remove("generate").is_some_and(|value| value.get() != "true")
        || requests_prewarm(body.get("prompt_cache_options").copied())?
    {
        return Err(TurnError::Invalid(
            "Send an independent turn with its full input and no stream ID.",
        ));
    }
    if body.get("store").is_none_or(|value| value.get() != "false") {
        return Err(TurnError::Invalid("Set store to false for this connection."));
    }
    let stream = serde_json::from_str::<&RawValue>("true").map_err(|_error| TurnError::Upstream)?;
    body.insert("stream".to_owned(), stream);
    let body = serde_json::to_vec(&body).map_err(|_error| TurnError::Invalid("Send valid Responses JSON."))?;
    if body.len() > MAX_MESSAGE_BYTES {
        return Err(TurnError::Invalid("Send a smaller response.create message."));
    }
    Ok(SubRequest {
        method: Method::POST,
        uri: Uri::from_static(PATH),
        headers: HeaderMap::from_iter([
            (header::CONTENT_TYPE, HeaderValue::from_static("application/json")),
            (header::ACCEPT, HeaderValue::from_static("text/event-stream")),
            (header::ACCEPT_ENCODING, HeaderValue::from_static("identity")),
        ]),
        body: body.into(),
    })
}

/// Determine whether the provider cache option overrides the command's generation flag.
fn requests_prewarm(options: Option<&RawValue>) -> Result<bool, TurnError> {
    /// Only read the option that controls whether the turn generates output.
    #[derive(Deserialize)]
    struct PromptCacheOptions {
        /// Prewarm without generating a response.
        #[serde(default)]
        prewarm: bool,
    }

    let Some(options) = options else { return Ok(false) };
    serde_json::from_str::<Option<PromptCacheOptions>>(options.get())
        .map(|options| options.is_some_and(|options| options.prewarm))
        .map_err(|_error| TurnError::Invalid("Use a boolean prompt_cache_options.prewarm value."))
}

/// Run a single authorized POST and dispose of the body before returning.
#[expect(
    clippy::too_many_lines,
    reason = "one callout body owner dispatches, relays and cancels"
)]
async fn run_turn(
    context: &ManagedWebSocketContext,
    io: &mut dyn ManagedWebSocketIo,
    request: SubRequest,
    deadline: Instant,
) -> Result<(), TurnError> {
    let callout = context
        .send_http(&request, MAX_MESSAGE_BYTES, MAX_RESPONSE_BYTES, deadline)
        .await
        .map_err(|error| {
            if error.is::<SessionClosed>() {
                TurnError::Closed
            } else if Instant::now() >= deadline {
                TurnError::Http(504)
            } else {
                TurnError::Upstream
            }
        })?;
    drop(request);
    let (response, mut body) = match callout.outcome {
        CalloutOutcome::Response(CalloutResponse::Streaming { response, body }) => (response, body),
        CalloutOutcome::Response(CalloutResponse::Buffered(response)) => {
            if callout.dial_attempts == 0
                && response.status == 400
                && let Some(error) = local_validation_error(&response.body)
            {
                return Err(TurnError::LocalValidation(error));
            }
            return Err(TurnError::Http(response.status));
        },
        _ => return Err(TurnError::Upstream),
    };
    let result = if !(200..300).contains(&response.status) {
        Err(TurnError::Http(response.status))
    } else if !response
        .headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(is_event_stream_content_type)
        || response.headers.contains_key(header::CONTENT_ENCODING)
        // HTTP can forward protected SSE verbatim. A WebSocket turn requires
        // normalized events and cannot forward the original representation.
        || super::stream_events::has_no_transform(&response.headers)
    {
        Err(TurnError::Upstream)
    } else {
        tokio::select! {
            biased;
            () = context.closed() => Err(TurnError::Closed),
            result = relay_events(io, body.as_mut(), deadline) => result,
        }
    };
    // Cancel and await Core's upstream disposal before accepting a new turn.
    // The operation itself stays inside the session future, with no spawned task.
    let terminal = match result {
        Ok(terminal) => terminal,
        Err(error) => {
            body.cancel().await;
            return Err(error);
        },
    };
    write_terminal(context, io, terminal, deadline).await
}

/// Deliver the final event or close the connection if receipt is ambiguous.
async fn write_terminal(
    context: &ManagedWebSocketContext,
    io: &mut dyn ManagedWebSocketIo,
    terminal: String,
    deadline: Instant,
) -> Result<(), TurnError> {
    // Once a terminal write starts, losing the receipt leaves delivery
    // ambiguous. Close the socket instead of sending a second outcome.
    tokio::select! {
        biased;
        () = context.closed() => Err(TurnError::Closed),
        () = tokio::time::sleep_until(deadline.into()) => Err(TurnError::Closed),
        result = io.send(ManagedWebSocketMessage::Text(terminal)) => result.map_err(|_error| TurnError::Closed),
    }
}

/// A pre-dial API error that the same gateway would return on HTTP POST.
#[derive(Debug, Deserialize, Serialize)]
struct LocalValidationError {
    /// OpenAI error category.
    #[serde(rename = "type")]
    kind: String,
    /// Stable error code.
    code: String,
    /// Gateway-generated client remedy.
    message: String,
    /// Offending request field, when known.
    param: Option<String>,
}

/// Accept local invalid-request details. Provider responses never reach here.
fn local_validation_error(body: &[u8]) -> Option<LocalValidationError> {
    /// HTTP error wrapper.
    #[derive(Deserialize)]
    struct ErrorEnvelope {
        /// HTTP error object.
        error: LocalValidationError,
    }

    let ErrorEnvelope { mut error } = serde_json::from_slice(body).ok()?;
    if error.kind != "invalid_request_error" {
        return None;
    }
    if error.param.as_deref() == Some("previous_input_messages") {
        "Include earlier messages in input instead of previous_input_messages.".clone_into(&mut error.message);
    }
    Some(error)
}

/// Apply WebSocket framing to the canonical HTTP events as they arrive.
async fn relay_events(
    io: &mut dyn ManagedWebSocketIo,
    body: &mut dyn StreamingResponseBody,
    deadline: Instant,
) -> Result<String, TurnError> {
    let mut parser = SseFrameParser::new(MAX_MESSAGE_BYTES);
    let mut terminal = None;
    while let Some(chunk) = tokio::select! {
        biased;
        () = tokio::time::sleep_until(deadline.into()) => return Err(TurnError::Http(504)),
        chunk = body.next_chunk() => chunk.map_err(|_error| TurnError::Upstream)?,
    } {
        // Bound the completed-frame batch as well as parser scratch. Await
        // each socket write before consuming more of the callout.
        for slice in chunk.chunks(8192) {
            for frame in parser.parse_chunk(slice).map_err(|_error| TurnError::Upstream)? {
                if let Some(text) = event_message(frame, &mut terminal)? {
                    // A lost write receipt makes delivery ambiguous. Close
                    // without attempting another frame on this socket.
                    tokio::time::timeout_at(deadline.into(), io.send(ManagedWebSocketMessage::Text(text)))
                        .await
                        .map_err(|_elapsed| TurnError::Closed)?
                        .map_err(|_error| TurnError::Closed)?;
                }
            }
        }
    }
    if parser.has_incomplete_frame() {
        return Err(TurnError::Upstream);
    }
    // The store and accounting filters may finish their work at HTTP EOF.
    // Release the single retained terminal only after that lifecycle completes.
    terminal.ok_or(TurnError::Upstream)
}

#[derive(Deserialize)]
/// Discriminator borrowed from the canonical JSON event.
struct EventType<'a> {
    /// Responses event name.
    #[serde(rename = "type", borrow)]
    kind: Cow<'a, str>,
}

/// Separate SSE transport markers and the held terminal from ordinary events.
fn event_message(frame: SseFrame, terminal: &mut Option<String>) -> Result<Option<String>, TurnError> {
    if frame.data == b"[DONE]" && terminal.is_some() {
        return Ok(None);
    }
    if terminal.is_some() {
        return Err(TurnError::Upstream);
    }
    let text = String::from_utf8(frame.data).map_err(|_error| TurnError::Upstream)?;
    let event: EventType<'_> = serde_json::from_str(&text).map_err(|_error| TurnError::Upstream)?;
    if frame.event_type.as_deref().is_some_and(|kind| kind != event.kind) {
        return Err(TurnError::Upstream);
    }
    // SSE errors do not have the WebSocket status and error envelope.
    if event.kind == "error" {
        return Err(TurnError::Upstream);
    }
    if matches!(
        event.kind.as_ref(),
        "response.completed" | "response.failed" | "response.incomplete"
    ) {
        *terminal = Some(text);
        return Ok(None);
    }
    // The HTTP lifecycle owns event fields and serialization. Move its JSON
    // into the WebSocket message without rebuilding or renumbering it.
    Ok(Some(text))
}

#[derive(Debug)]
/// Client-safe result of a failed turn.
enum TurnError {
    /// Unrecognized or unsupported command.
    Invalid(&'static str),
    /// An HTTP rejection returned by the execution chain.
    Http(u16),
    /// A client validation rejection produced before contacting the backend.
    LocalValidation(LocalValidationError),
    /// A named-lane command on a connection that supports one lane.
    LaneRejected {
        /// Validated correlation ID from the rejected command.
        id: String,
        /// Whether the command repeated a top-level routing field.
        duplicate_model: bool,
    },
    /// The inference response could not be consumed as Responses events.
    Upstream,
    /// The socket is unavailable for further messages.
    Closed,
}

impl TurnError {
    /// Allow a bounded error write after an inference timeout. A pending
    /// socket write instead ends the session without a second outcome.
    fn write_deadline(&self, deadline: Instant, expires: Instant) -> Instant {
        if matches!(self, Self::Http(504)) {
            expires.min(Instant::now() + Duration::from_secs(1))
        } else {
            deadline
        }
    }

    /// Serialize a Responses WebSocket error without copying upstream failure text.
    #[expect(
        clippy::too_many_lines,
        reason = "one table maps HTTP and transport errors to the wire shape"
    )]
    fn into_message(self) -> String {
        let (status, kind, code, message) = match self {
            Self::Invalid(message) => (400, "invalid_request_error", "invalid_request", message),
            Self::LocalValidation(error) => return json!({"type":"error", "status":400, "error":error}).to_string(),
            Self::LaneRejected { id, duplicate_model } => {
                let (code, param, message) = if duplicate_model {
                    ("invalid_request", "model", DUPLICATE_MODEL_MESSAGE)
                } else {
                    (
                        "unsupported_parameter",
                        "stream_id",
                        "Omit stream_id for an independent turn.",
                    )
                };
                return json!({
                    "type": "error", "status": 400, "stream_id": id,
                    "error": {
                        "type": "invalid_request_error", "code": code, "param": param, "message": message,
                    },
                })
                .to_string();
            },
            Self::Http(status @ (401 | 403)) => (
                status,
                "permission_error",
                "operation_denied",
                "This principal cannot create the requested response.",
            ),
            Self::Http(429) => (
                429,
                "rate_limit_error",
                "rate_limit_exceeded",
                "Wait before creating another response.",
            ),
            Self::Http(status @ 400..=499) => (
                status,
                "invalid_request_error",
                "request_rejected",
                "Check the Responses request and try again.",
            ),
            Self::Http(504) => (
                504,
                "server_error",
                "response_timeout",
                "The response did not complete in time.",
            ),
            Self::Http(status @ 500..=599) => (
                status,
                "server_error",
                "upstream_error",
                "The Responses stream could not be completed.",
            ),
            Self::Closed | Self::Http(_) | Self::Upstream => (
                502,
                "server_error",
                "upstream_error",
                "The Responses stream could not be completed.",
            ),
        };
        json!({
            "type": "error",
            "status": status,
            "error": { "type": kind, "code": code, "message": message, "param": null },
        })
        .to_string()
    }
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "test assertions")]
#[allow(clippy::unwrap_used, reason = "unit tests")]
mod tests {
    use serde_json::Value;

    use super::*;

    #[test]
    fn create_request_forces_streaming_and_consumes_websocket_fields() {
        let request = create_request(ManagedWebSocketMessage::Text(
            r#"{"type":"response.create","generate":true,"model":"vllm","input":"hello","store":false}"#.to_owned(),
        ))
        .unwrap();
        assert_eq!(request.method, Method::POST);
        assert_eq!(request.uri, PATH);
        assert_eq!(request.headers.len(), 3);
        assert_eq!(request.headers.get(header::ACCEPT_ENCODING).unwrap(), "identity");
        assert_eq!(
            serde_json::from_slice::<Value>(&request.body).unwrap(),
            json!({"model":"vllm","input":"hello","stream":true,"store":false})
        );
    }

    #[test]
    fn create_request_rejects_unsupported_transport_fields() {
        let independent = "Send an independent turn with its full input and no stream ID.";
        let implicit_streaming = "Omit stream and background from response.create messages.";
        for (field, value, reason) in [
            ("previous_response_id", r#""resp_1""#, independent),
            ("conversation", r#""conv_1""#, independent),
            ("generate", "false", independent),
            ("prompt_cache_options", r#"{"prewarm":true}"#, independent),
            ("stream_id", "null", "Omit stream_id for an independent turn."),
            ("stream", "false", implicit_streaming),
            ("background", "false", implicit_streaming),
        ] {
            let text = format!(r#"{{"type":"response.create","store":false,"{field}":{value}}}"#);
            assert_invalid_command(&text, reason);
        }
    }

    #[test]
    fn create_request_rejects_invalid_envelopes_and_storage() {
        assert_invalid_command("[]", "Send a JSON object with type response.create.");
        assert_invalid_command(
            r#"{"type":"response.cancel","store":false}"#,
            "This connection supports response.create.",
        );
        assert_invalid_command(
            r#"{"type":"response.create","model":"a","\u006dodel":"b","store":false}"#,
            DUPLICATE_MODEL_MESSAGE,
        );
        for text in [
            r#"{"type":"response.create"}"#,
            r#"{"type":"response.create","store":true}"#,
        ] {
            assert_invalid_command(text, "Set store to false for this connection.");
        }
        assert_invalid_command(
            &" ".repeat(MAX_MESSAGE_BYTES + 1),
            "Send a smaller response.create message.",
        );
        assert!(create_request(ManagedWebSocketMessage::Binary(bytes::Bytes::new())).is_err());
    }

    /// Check the error reason so each case isolates the field it rejects.
    fn assert_invalid_command(text: &str, reason: &str) {
        let result = create_request(ManagedWebSocketMessage::Text(text.to_owned()));
        assert!(
            matches!(result, Err(TurnError::Invalid(actual)) if actual == reason),
            "{reason}"
        );
    }

    #[test]
    fn create_request_preserves_raw_tool_values_and_stream_options() {
        let text = r#"{"type":"response.create","store":false,"stream_options":{"include_obfuscation":false},"tools":[{"type":"function","name":"f","parameters":{"const":18446744073709551617}}]}"#;
        let request = create_request(ManagedWebSocketMessage::Text(text.to_owned())).unwrap();
        let body = std::str::from_utf8(&request.body).unwrap();
        assert!(body.contains(r#""const":18446744073709551617"#));
        assert!(body.contains(r#""stream_options":{"include_obfuscation":false}"#));
    }

    #[test]
    fn http_server_failures_keep_their_websocket_status() {
        for status in [500, 503, 504] {
            let payload: Value = serde_json::from_str(&TurnError::Http(status).into_message()).unwrap();
            assert_eq!(payload.get("status").and_then(Value::as_u64), Some(u64::from(status)));
        }
    }

    #[test]
    fn event_adapter_preserves_payload_and_requires_a_json_terminal() {
        let mut parser = SseFrameParser::new(1024);
        let mut terminal = None;
        let mut messages = parser
            .parse_chunk(b": heartbeat\r\nevent: response.output_text.delta\r\ndata: {\r\ndata: \"type\":\"response.output_text.delta\"}\r\n\r\n")
            .unwrap();
        assert_eq!(
            event_message(messages.pop().unwrap(), &mut terminal)
                .unwrap()
                .as_deref(),
            Some("{\n\"type\":\"response.output_text.delta\"}")
        );
        for frame in parser.parse_chunk(b"data: [DONE]\n\n").unwrap() {
            assert!(event_message(frame, &mut terminal).is_err());
        }
        for frame in parser
            .parse_chunk(b"data: {\"type\":\"response.completed\"}\n\ndata: [DONE]\n\n")
            .unwrap()
        {
            assert!(event_message(frame, &mut terminal).unwrap().is_none());
        }
        assert_eq!(terminal.as_deref(), Some(r#"{"type":"response.completed"}"#));
    }

    #[tokio::test]
    async fn terminal_write_timeout_closes_with_receipt_pending() {
        let context = ManagedWebSocketContext::new(Uri::from_static(PATH), None);
        for terminal in [
            r#"{"type":"response.completed"}"#.to_owned(),
            TurnError::Http(429).into_message(),
        ] {
            let mut io = StalledReceipt::default();
            let deadline = Instant::now() + Duration::from_millis(40);
            let result = write_terminal(&context, &mut io, terminal.clone(), deadline).await;
            assert!(matches!(result, Err(TurnError::Closed)));
            assert_eq!(io.text.as_deref(), Some(terminal.as_str()));
        }
    }

    /// Simulate a wire write that completed before its receipt arrived.
    #[derive(Default)]
    struct StalledReceipt {
        /// Frame already delivered to the peer.
        text: Option<String>,
    }

    #[async_trait]
    impl ManagedWebSocketIo for StalledReceipt {
        async fn receive(&mut self) -> Result<Option<ManagedWebSocketMessage>, FilterError> {
            Ok(None)
        }

        async fn send(&mut self, message: ManagedWebSocketMessage) -> Result<(), FilterError> {
            if let ManagedWebSocketMessage::Text(text) = message {
                self.text = Some(text);
            }
            std::future::pending().await
        }
    }
}
