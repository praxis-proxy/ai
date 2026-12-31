// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Chat Completions operation registry.
//!
//! Operation identity comes from the request head — method, path, and protocol
//! headers — rather than from body heuristics, so a request is recognized before
//! any payload is read.
//!
//! Praxis proxies the Chat Completions contract rather than owning it, so these
//! operations declare their runtime request-body shape without an
//! `OwnedOperationContract`. Operation IDs are the official ones from the pinned
//! OpenAI specification, reproduced verbatim including upstream's casing.

use std::ops::Deref;

use crate::{
    openai::operation::OpenAiOperationSpec,
    operation::{
        ApplicationProtocol, HandlingMode, HttpMethod, OperationEntry, OperationSpec, RequestBody, RouteParams,
        Transport, match_operation,
    },
};

/// Application protocol these operations belong to.
///
/// Declared beside the registry that owns it, so registering a protocol
/// never edits a shared list.
const APPLICATION_PROTOCOL: ApplicationProtocol = ApplicationProtocol::new("openai_chat_completions");

/// Static metadata for one Chat Completions operation.
#[derive(Clone, Copy)]
pub struct ChatCompletionsOperationSpec {
    /// Runtime operation.
    pub operation: ChatCompletionsOperation,
    /// Shared operation metadata.
    pub definition: OpenAiOperationSpec,
}

impl Deref for ChatCompletionsOperationSpec {
    type Target = OpenAiOperationSpec;

    fn deref(&self) -> &Self::Target {
        &self.definition
    }
}

impl OperationEntry for ChatCompletionsOperationSpec {
    fn spec(&self) -> &OperationSpec {
        &self.definition.runtime
    }
}

/// Convert a registry body declaration into a runtime request-body shape.
macro_rules! request_body_shape {
    ([none]) => {
        RequestBody::None
    };
    ([required json]) => {
        RequestBody::Json { required: true }
    };
}

/// Declare each Chat Completions operation once and derive its runtime metadata.
macro_rules! chat_completions_operations {
    (
        $(
            $operation:ident {
                operation_id: $operation_id:literal,
                method: $method:ident,
                transport: $transport:ident,
                path: $path:literal,
                mode: $mode:ident,
                body: $body:tt $(,)?
            }
        ),+ $(,)?
    ) => {
        /// One Chat Completions operation recognized from the request head.
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        pub enum ChatCompletionsOperation {
            $(
                #[doc = concat!(stringify!($method), " /v1", $path)]
                $operation,
            )+
        }

        /// All Chat Completions operations recognized by Praxis.
        pub const OPERATION_SPECS: &[ChatCompletionsOperationSpec] = &[
            $(
                ChatCompletionsOperationSpec {
                    operation: ChatCompletionsOperation::$operation,
                    definition: OpenAiOperationSpec {
                        runtime: OperationSpec {
                            application_protocol: APPLICATION_PROTOCOL,
                            operation_id: $operation_id,
                            method: HttpMethod::$method,
                            transport: Transport::$transport,
                            runtime_path: concat!("/v1", $path),
                            mode: HandlingMode::$mode,
                            request_body: request_body_shape!($body),
                        },
                        spec_path: $path,
                        #[cfg(any(feature = "openai-conversations", feature = "openai-files", feature = "openai-responses-openapi", feature = "openai-vector-stores"))]
                        owned_contract: None,
                    },
                },
            )+
        ];
    };
}

chat_completions_operations! {
    ListChatCompletions {
        operation_id: "listChatCompletions",
        method: Get,
        transport: Http,
        path: "/chat/completions",
        mode: Passthrough,
        body: [none],
    },
    CreateChatCompletion {
        operation_id: "createChatCompletion",
        method: Post,
        transport: Http,
        path: "/chat/completions",
        mode: Passthrough,
        body: [required json],
    },
    GetChatCompletion {
        operation_id: "getChatCompletion",
        method: Get,
        transport: Http,
        path: "/chat/completions/{completion_id}",
        mode: Passthrough,
        body: [none],
    },
    UpdateChatCompletion {
        operation_id: "updateChatCompletion",
        method: Post,
        transport: Http,
        path: "/chat/completions/{completion_id}",
        mode: Passthrough,
        body: [required json],
    },
    DeleteChatCompletion {
        operation_id: "deleteChatCompletion",
        method: Delete,
        transport: Http,
        path: "/chat/completions/{completion_id}",
        mode: Passthrough,
        body: [none],
    },
    GetChatCompletionMessages {
        operation_id: "getChatCompletionMessages",
        method: Get,
        transport: Http,
        path: "/chat/completions/{completion_id}/messages",
        mode: Passthrough,
        body: [none],
    },
}

/// One matched Chat Completions route.
#[derive(Clone, Copy)]
pub(crate) struct MatchedChatCompletionsRoute<'a> {
    /// Matched operation metadata.
    pub spec: &'static ChatCompletionsOperationSpec,
    /// Borrowed path parameters, captured by the shared matcher.
    pub(crate) params: RouteParams<'a>,
}

/// Return all Chat Completions operation specs.
#[must_use]
pub const fn operation_specs() -> &'static [ChatCompletionsOperationSpec] {
    OPERATION_SPECS
}

/// Match a request head to a Chat Completions operation.
///
/// Chat Completions is reached over plain HTTP only.
pub(crate) fn match_route<'a>(method: &str, path: &'a str) -> Option<MatchedChatCompletionsRoute<'a>> {
    match_operation(OPERATION_SPECS, method, path, Transport::Http).map(|matched| MatchedChatCompletionsRoute {
        spec: matched.spec,
        params: matched.params,
    })
}

/// Whether a matched operation head is the Chat Completions create call.
///
/// Consumers that act only on the inference-bearing request — such as the format
/// producer that publishes the model fact — use this to distinguish
/// `createChatCompletion` from the other operations that share the
/// `openai_chat_completions` protocol (list, get, update, delete, messages).
/// Matching the registry entry rather than a bare string keeps the check tied to
/// the pinned operation ID.
pub(crate) fn is_create_chat_completion(protocol: ApplicationProtocol, operation_id: &str) -> bool {
    protocol == APPLICATION_PROTOCOL
        && OPERATION_SPECS.iter().any(|spec| {
            spec.operation == ChatCompletionsOperation::CreateChatCompletion && spec.operation_id() == operation_id
        })
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::unwrap_used, reason = "tests")]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn registry_keys_and_operation_ids_are_unique() {
        let keys = OPERATION_SPECS
            .iter()
            .map(|spec| (spec.method(), spec.transport().as_str(), spec.spec_path))
            .collect::<BTreeSet<_>>();
        assert_eq!(keys.len(), OPERATION_SPECS.len(), "duplicate method/transport/path key");

        let ids = OPERATION_SPECS
            .iter()
            .map(|spec| spec.operation_id())
            .collect::<BTreeSet<_>>();
        assert_eq!(ids.len(), OPERATION_SPECS.len(), "duplicate operation ID");
    }

    #[test]
    fn every_registered_operation_resolves_from_its_own_template() {
        for spec in OPERATION_SPECS {
            let path = spec.runtime_path().replace("{completion_id}", "chatcmpl_test");
            let matched = match_route(spec.method().as_str(), &path).unwrap();
            assert_eq!(
                matched.spec.operation,
                spec.operation,
                "{} {path} resolved to the wrong operation",
                spec.method().as_str()
            );
        }
    }

    #[test]
    fn identifier_paths_capture_the_completion_id() {
        let matched = match_operation(
            OPERATION_SPECS,
            "GET",
            "/v1/chat/completions/chatcmpl_abc123",
            Transport::Http,
        )
        .unwrap();
        assert_eq!(matched.spec.operation, ChatCompletionsOperation::GetChatCompletion);
        assert_eq!(matched.params.get("completion_id"), Some("chatcmpl_abc123"));

        let matched = match_operation(
            OPERATION_SPECS,
            "GET",
            "/v1/chat/completions/chatcmpl_abc123/messages",
            Transport::Http,
        )
        .unwrap();
        assert_eq!(
            matched.spec.operation,
            ChatCompletionsOperation::GetChatCompletionMessages
        );
        assert_eq!(matched.params.get("completion_id"), Some("chatcmpl_abc123"));
    }

    #[test]
    fn is_create_chat_completion_matches_only_the_create_operation() {
        let create = match_route("POST", "/v1/chat/completions").unwrap();
        assert!(
            is_create_chat_completion(create.spec.application_protocol(), create.spec.operation_id()),
            "createChatCompletion head should be recognized"
        );

        for spec in OPERATION_SPECS {
            if spec.operation == ChatCompletionsOperation::CreateChatCompletion {
                continue;
            }
            assert!(
                !is_create_chat_completion(spec.application_protocol(), spec.operation_id()),
                "{:?} must not be treated as the create operation",
                spec.operation
            );
        }
    }

    #[test]
    fn is_create_chat_completion_rejects_a_foreign_protocol() {
        assert!(
            !is_create_chat_completion(ApplicationProtocol::new("openai_responses"), "createChatCompletion"),
            "a matching operation ID under another protocol must not match"
        );
    }

    #[test]
    fn create_and_list_are_separated_without_reading_a_body() {
        let create = match_route("POST", "/v1/chat/completions").unwrap();
        assert_eq!(create.spec.operation, ChatCompletionsOperation::CreateChatCompletion);

        let list = match_route("GET", "/v1/chat/completions").unwrap();
        assert_eq!(list.spec.operation, ChatCompletionsOperation::ListChatCompletions);
    }

    #[test]
    fn trailing_slash_and_query_string_are_normalized() {
        for path in [
            "/v1/chat/completions",
            "/v1/chat/completions/",
            "/v1/chat/completions?limit=5",
            "/v1/chat/completions/?limit=5",
        ] {
            let matched = match_route("POST", path).unwrap();
            assert_eq!(
                matched.spec.operation,
                ChatCompletionsOperation::CreateChatCompletion,
                "{path}"
            );
        }
    }

    #[test]
    fn unsupported_methods_and_paths_do_not_match() {
        for (method, path) in [
            ("PUT", "/v1/chat/completions"),
            ("PATCH", "/v1/chat/completions/chatcmpl_abc"),
            ("DELETE", "/v1/chat/completions"),
            ("GET", "/v1/chat/completions/chatcmpl_abc/other"),
            ("POST", "/v1/chat/completions/chatcmpl_abc/messages"),
        ] {
            assert!(
                match_route(method, path).is_none(),
                "{method} {path} must not match a Chat Completions operation"
            );
        }
    }

    #[test]
    fn body_shapes_match_the_pinned_specification() {
        for spec in OPERATION_SPECS {
            let expected = match spec.operation {
                ChatCompletionsOperation::CreateChatCompletion | ChatCompletionsOperation::UpdateChatCompletion => {
                    RequestBody::Json { required: true }
                },
                _ => RequestBody::None,
            };
            assert_eq!(
                spec.request_body(),
                expected,
                "{:?} reported the wrong body shape",
                spec.operation
            );
        }
    }

    #[cfg(feature = "openai-conversations")]
    #[test]
    fn registry_proxies_without_inspecting_or_owning_the_contract() {
        assert!(
            OPERATION_SPECS
                .iter()
                .all(|spec| spec.mode() == HandlingMode::Passthrough && spec.owned_contract().is_none()),
            "Praxis proxies Chat Completions without inspecting or owning the contract"
        );
    }
}
