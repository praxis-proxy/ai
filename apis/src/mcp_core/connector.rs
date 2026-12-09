// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Operator connector configuration shared by MCP resolution filters.

use std::collections::HashSet;

use praxis_filter::FilterError;
use serde::Deserialize;
use url::Url;

/// Maximum number of connectors allowed in filter configuration.
const MAX_CONNECTORS: usize = 64;
/// Maximum length in bytes for a connector ID.
pub(crate) const MAX_CONNECTOR_ID_LEN: usize = 128;
/// Maximum length in bytes for a connector server URL.
const MAX_CONNECTOR_URL_LEN: usize = 2048;
/// Host of the internal URL that identifies a `broker_path` connector in MCP
/// tool entries, which are keyed by `server_url` for fingerprints, display, and
/// session pooling. The transport never dials it: a broker connector's
/// exchanges stage no destination and the `outbound_chain` selects one. The
/// reserved `.invalid` name keeps it unresolvable. Goes away with `server_url`
/// (#2191 Phase 6).
#[cfg(any(feature = "openai-mcp-tools", feature = "anthropic-mcp-connector"))]
const BROKER_LABEL_HOST: &str = "mcp-broker.invalid";

// -----------------------------------------------------------------------------
// ConnectorConfig
// -----------------------------------------------------------------------------

/// Configuration for a named MCP connector, dialed at its `server_url` or
/// served by the `mcp` broker at its `broker_path`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ConnectorConfig {
    /// Connector identifier referenced in requests.
    pub id: String,
    /// MCP server URL for this connector. Required unless `broker_path` is
    /// set.
    #[serde(default)]
    pub server_url: String,
    /// Path of the `mcp` broker in the filter's `outbound_chain` that serves
    /// this connector, in place of `server_url`; the broker selects the MCP
    /// server. When one connector sets it, every connector must, and the
    /// filter must reject client-selected servers: `require_connector: true`
    /// for `openai_mcp_connector`, `allow_client_servers: false` (the default)
    /// for `anthropic_mcp_connector`, which then selects the connector by
    /// `mcp_servers[].name`.
    #[serde(default)]
    pub broker_path: Option<String>,
    /// Operator policy for tools from this connector. Defaults to `deny` and is
    /// enforced in protected mode: `allow_all` admits every tool, while
    /// `read_only` admits only tools the service affirmatively classifies as
    /// read-only. This classification does not itself prevent side effects;
    /// enforce write restrictions at the service or with scoped credentials.
    #[serde(default)]
    pub tool_policy: ConnectorToolPolicyConfig,
}

/// Operator policy for tools supplied by one connector. Defaults to `deny`.
#[derive(Debug, Default, Clone, Copy, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ConnectorToolPolicyConfig {
    /// Exclude the connector without contacting it. This is the default.
    #[default]
    Deny,
    /// Admit all tools from the connector, including tools that write.
    AllowAll,
    /// Admit only tools affirmatively classified as read-only by the connector.
    ReadOnly,
}

impl ConnectorToolPolicyConfig {
    /// Snapshot as the request-scoped admission policy.
    pub(crate) fn snapshot(self) -> super::admission::ConnectorToolPolicy {
        use super::admission::ConnectorToolPolicy;
        match self {
            Self::Deny => ConnectorToolPolicy::Deny,
            Self::AllowAll => ConnectorToolPolicy::AllowAll,
            Self::ReadOnly => ConnectorToolPolicy::ReadOnly,
        }
    }
}

/// Operator admission mode for MCP tool metadata.
#[derive(Debug, Default, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ToolAdmissionMode {
    /// Standard advisory behavior; unchanged. This is the default.
    #[default]
    Advisory,
    /// Operator-enforced protection.
    Protected,
}

/// Operator metadata-admission policy for MCP tool resolution.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ToolAdmissionConfig {
    /// Admission mode (`advisory` default, or `protected`).
    #[serde(default)]
    pub mode: ToolAdmissionMode,
}

impl ToolAdmissionConfig {
    /// Snapshot as the request-scoped admission policy type.
    pub(crate) fn snapshot(&self) -> super::admission::McpAdmissionPolicy {
        super::admission::McpAdmissionPolicy {
            mode: match self.mode {
                ToolAdmissionMode::Advisory => super::admission::McpAdmissionMode::Advisory,
                ToolAdmissionMode::Protected => super::admission::McpAdmissionMode::Protected,
            },
        }
    }
}

#[cfg(any(feature = "openai-mcp-tools", feature = "anthropic-mcp-connector"))]
impl ConnectorConfig {
    /// The URL that identifies this connector's target: its `server_url`, or
    /// for a broker connector an internal label whose path is `broker_path`.
    pub(crate) fn target_url(&self) -> Result<Url, url::ParseError> {
        match self.broker_path.as_deref() {
            Some(path) => Url::parse(&format!("http://{BROKER_LABEL_HOST}{path}")),
            None => Url::parse(&self.server_url),
        }
    }
}

/// Validate connector configuration entries.
pub(crate) fn validate_connectors(filter: &str, connectors: &[ConnectorConfig]) -> Result<(), FilterError> {
    if connectors.len() > MAX_CONNECTORS {
        return Err(format!(
            "{filter}: too many connectors: {} exceeds limit of {MAX_CONNECTORS}",
            connectors.len()
        )
        .into());
    }
    let mut seen_ids = HashSet::new();
    for connector in connectors {
        validate_single_connector(filter, connector)?;
        if !seen_ids.insert(connector.id.as_str()) {
            return Err(format!("{filter}: duplicate connector id \"{}\"", connector.id).into());
        }
    }
    Ok(())
}

/// Validate a single connector's ID and its URL or broker path.
fn validate_single_connector(filter: &str, connector: &ConnectorConfig) -> Result<(), FilterError> {
    let id = connector.id.as_str();
    validate_connector_id(filter, id)?;
    match connector.broker_path.as_deref() {
        Some(_) if !connector.server_url.is_empty() => {
            Err(format!("{filter}: connector \"{id}\" sets both server_url and broker_path; set one").into())
        },
        Some(path) => validate_broker_path(filter, path, id),
        None => validate_connector_server_url(filter, &connector.server_url, id),
    }
}

/// Check how a filter instance dials its MCP servers.
///
/// A `broker_path` connector needs an `outbound_chain` holding the broker, and
/// every connector exchange runs through that chain. A URL connector there
/// could reach the broker, so connectors set `broker_path` on all or none.
///
/// Request-named servers never run that chain: they run the filter's
/// `client_server_chain`. So a filter that accepts them must configure one;
/// `client_servers_rule` names the setting that accepts them.
pub(crate) fn validate_dial_modes(
    filter: &str,
    connectors: &[ConnectorConfig],
    accepts_client_servers: bool,
    client_servers_rule: &str,
    has_client_server_chain: bool,
) -> Result<(), FilterError> {
    if accepts_client_servers && !has_client_server_chain {
        return Err(format!(
            "{filter}: {client_servers_rule} requires client_server_chain, the chain request-named MCP servers \
             run; it must hold a `policy` filter"
        )
        .into());
    }
    if connectors.iter().any(|connector| connector.broker_path.is_some())
        && let Some(url_connector) = connectors.iter().find(|connector| connector.broker_path.is_none())
    {
        return Err(format!(
            "{filter}: connector \"{}\" sets server_url while another connector sets broker_path; \
             set broker_path on every connector or on none",
            url_connector.id
        )
        .into());
    }
    Ok(())
}

/// Bind the chain that request-named MCP servers run.
///
/// The chain must hold a top-level `policy` filter, so no request-named server
/// is dialed unauthorized. The MCP transport stages each destination from the
/// server URL under core's URL resolution policy, so the chain needs no
/// destination selector.
#[cfg(any(feature = "openai-mcp-tools", feature = "anthropic-mcp-connector"))]
pub(crate) fn bind_client_server_chain(
    filter: &str,
    chain: &praxis_core::config::ChainRef,
    ctx: &praxis_filter::ChainBindingContext<'_>,
) -> Result<std::sync::Arc<praxis_filter::FilterPipeline>, FilterError> {
    let pipeline = ctx
        .bind_chain(chain)
        .map_err(|error| FilterError::from(format!("{filter}: client_server_chain failed to bind: {error}")))?;
    require_client_server_policy(filter, &pipeline)?;
    Ok(std::sync::Arc::new(pipeline))
}

/// Reject a `client_server_chain` without a top-level `policy` filter.
#[cfg(any(feature = "openai-mcp-tools", feature = "anthropic-mcp-connector"))]
pub(crate) fn require_client_server_policy(
    filter: &str,
    pipeline: &praxis_filter::FilterPipeline,
) -> Result<(), FilterError> {
    if pipeline.contains_filter("policy") {
        Ok(())
    } else {
        Err(format!("{filter}: client_server_chain must hold a `policy` filter").into())
    }
}

/// Validate a broker path: an absolute path with no query or fragment that
/// URL parsing leaves unchanged.
///
/// The connector's identity URL carries this path, and the broker matches the
/// path it receives. A `\` or a `.`/`..` segment would be rewritten by URL
/// parsing, so the exchange would carry a path other than the configured one.
fn validate_broker_path(filter: &str, path: &str, id: &str) -> Result<(), FilterError> {
    let well_formed = path.starts_with('/')
        && path.len() <= MAX_CONNECTOR_URL_LEN
        && path
            .bytes()
            .all(|b| b.is_ascii_graphic() && b != b'?' && b != b'#' && b != b'%')
        && Url::parse(&format!("http://broker.invalid{path}")).is_ok_and(|url| url.path() == path);
    if !well_formed {
        return Err(format!(
            "{filter}: connector \"{id}\" broker_path must be an absolute path without query, fragment, escapes, \
             backslashes, or dot segments"
        )
        .into());
    }
    Ok(())
}

/// Validate connector ID is non-empty and within length limit.
fn validate_connector_id(filter: &str, id: &str) -> Result<(), FilterError> {
    if id.is_empty() {
        return Err(format!("{filter}: connector id must not be empty").into());
    }
    if id.len() > MAX_CONNECTOR_ID_LEN {
        return Err(format!("{filter}: connector id \"{id}\" exceeds {MAX_CONNECTOR_ID_LEN} bytes").into());
    }
    Ok(())
}

/// Validate connector server URL string and parse it.
fn validate_connector_server_url(filter: &str, server_url: &str, id: &str) -> Result<(), FilterError> {
    if server_url.is_empty() {
        return Err(format!("{filter}: connector \"{id}\" has empty server_url").into());
    }
    if server_url.len() > MAX_CONNECTOR_URL_LEN {
        return Err(format!("{filter}: connector \"{id}\" server_url exceeds {MAX_CONNECTOR_URL_LEN} bytes").into());
    }
    let url = Url::parse(server_url)
        .map_err(|e| FilterError::from(format!("{filter}: connector \"{id}\" has invalid server_url: {e}")))?;
    validate_connector_url(filter, &url, id)
}

/// Validate a connector URL's scheme, host, and credentials.
fn validate_connector_url(filter: &str, url: &Url, connector_id: &str) -> Result<(), FilterError> {
    match url.scheme() {
        "http" | "https" => {},
        scheme => {
            return Err(format!(
                "{filter}: connector \"{connector_id}\" server_url must use http or https, got \"{scheme}\""
            )
            .into());
        },
    }
    if url.host().is_none() {
        return Err(format!("{filter}: connector \"{connector_id}\" server_url has no host").into());
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(format!("{filter}: connector \"{connector_id}\" server_url must not contain credentials").into());
    }
    Ok(())
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::unwrap_used, clippy::indexing_slicing, reason = "tests")]
mod tests {
    use super::*;

    fn connectors(yaml: &str) -> Vec<ConnectorConfig> {
        serde_yaml::from_str(yaml).unwrap()
    }

    #[cfg(any(feature = "openai-mcp-tools", feature = "anthropic-mcp-connector"))]
    #[test]
    fn broker_path_connector_gets_an_unresolvable_label_url() {
        let parsed = connectors("[{id: tools, broker_path: /mcp}]");
        validate_connectors("f", &parsed).unwrap();
        let url = parsed[0].target_url().unwrap();
        assert_eq!(url.as_str(), "http://mcp-broker.invalid/mcp");
    }

    #[test]
    fn broker_connectors_reject_url_connectors() {
        let mixed =
            connectors("[{id: tools, broker_path: /mcp}, {id: web, server_url: 'https://mcp.example.com/mcp'}]");
        let error = validate_dial_modes("f", &mixed, false, "rule", false)
            .unwrap_err()
            .to_string();
        assert!(error.contains("connector \"web\" sets server_url"), "{error}");
    }

    #[test]
    fn accepting_client_servers_requires_a_client_server_chain() {
        let brokered = connectors("[{id: tools, broker_path: /mcp}]");
        let urls = connectors("[{id: web, server_url: 'https://mcp.example.com/mcp'}]");
        for parsed in [&brokered, &urls, &Vec::new()] {
            let error = validate_dial_modes("f", parsed, true, "the rule", false)
                .unwrap_err()
                .to_string();
            assert!(error.contains("the rule requires client_server_chain"), "{error}");
            validate_dial_modes("f", parsed, true, "the rule", true).unwrap();
            // Rejecting client servers needs no chain, and ignores one.
            validate_dial_modes("f", parsed, false, "the rule", false).unwrap();
            validate_dial_modes("f", parsed, false, "the rule", true).unwrap();
        }
    }

    #[cfg(any(feature = "openai-mcp-tools", feature = "anthropic-mcp-connector"))]
    #[test]
    fn client_server_chain_must_hold_policy() {
        let registry = praxis_filter::FilterRegistry::with_builtins();
        let pipeline = praxis_filter::FilterPipeline::build(&mut [], &registry).unwrap();
        let error = require_client_server_policy("f", &pipeline).unwrap_err().to_string();
        assert!(error.contains("client_server_chain must hold a `policy` filter"), "{error}");
    }

    #[test]
    fn broker_path_and_server_url_are_mutually_exclusive() {
        let parsed = connectors("[{id: tools, broker_path: /mcp, server_url: 'https://mcp.example.com/mcp'}]");
        let error = validate_connectors("f", &parsed).unwrap_err().to_string();
        assert!(error.contains("sets both server_url and broker_path"), "{error}");
    }

    #[test]
    fn broker_path_must_be_a_plain_absolute_path() {
        for path in [
            "mcp",
            "/mcp?x=1",
            "/mcp#a",
            "/m%63p",
            "/a b",
            "",
            "/a\\b",
            "/a/../mcp",
            "/./mcp",
            "/mcp/.",
        ] {
            let parsed = vec![ConnectorConfig {
                id: "tools".to_owned(),
                server_url: String::new(),
                broker_path: Some(path.to_owned()),
                tool_policy: ConnectorToolPolicyConfig::default(),
            }];
            assert!(
                validate_connectors("f", &parsed).is_err(),
                "broker_path {path:?} must be rejected"
            );
        }
    }

    #[test]
    fn connector_without_server_url_or_broker_path_is_rejected() {
        let parsed = connectors("[{id: tools}]");
        let error = validate_connectors("f", &parsed).unwrap_err().to_string();
        assert!(error.contains("empty server_url"), "{error}");
    }
}
