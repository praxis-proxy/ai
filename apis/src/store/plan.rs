// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Offline store planning shared by serving transports.
//!
//! Transports supply chain roots and compiled backend factories. This module
//! discovers filter-owned stores, normalizes their configs, shares compatible
//! backends and rejects ambiguous bindings before any database is opened.

#[cfg(feature = "openai-conversations")]
use std::collections::HashSet;
use std::{collections::HashMap, sync::Arc};

#[cfg(feature = "openai-conversations")]
use praxis_ai_store::EffectiveConfigKey;
use praxis_ai_store::{
    BackendError, BackendNamespaceKey, ReaperConfig, ReaperPolicy, SchemaObject, StoreBackendFactory,
};
use praxis_ai_store_lifecycle::{ProvisionError, StoreRef};
use praxis_core::config::FilterEntry;
use praxis_filter::{FilterError, parse_filter_config};
use serde_json::Value;

#[cfg(feature = "openai-conversations")]
use super::{CONVERSATIONS_STORE_FILTER_NAME, CONVERSATIONS_STORE_NAME, conversations_store_ref_config};
use super::{DEFAULT_STORE_NAME, RESPONSE_STORE_FILTER_NAME, discovery::find_store_configs};
#[cfg(feature = "openai-files")]
use super::{FILE_CATALOG_NAME, FILES_FILTER_NAME, files_catalog_backend_id, files_store_ref_config};

/// Location of a store reference within a transport's registry plans.
pub type StoreRefLocation = (usize, usize);

/// Discover stores reachable from the selected root chains, without connecting.
///
/// # Errors
///
/// Rejects malformed nested filters or store configurations.
pub fn discover_store_refs(
    roots: &[String],
    chains: &HashMap<&str, &[FilterEntry]>,
) -> Result<Vec<StoreRef>, ProvisionError> {
    let configs = find_store_configs(roots, chains, RESPONSE_STORE_FILTER_NAME)
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .map_err(|source| backend_error(DEFAULT_STORE_NAME, source))?;
    #[cfg_attr(
        not(any(feature = "openai-conversations", feature = "openai-files")),
        expect(unused_mut, reason = "only the conversations and files discovery extend the refs")
    )]
    let mut refs: Vec<StoreRef> = configs.iter().map(response_store_ref).collect::<Result<_, _>>()?;
    #[cfg(feature = "openai-conversations")]
    {
        let configs = find_store_configs(roots, chains, CONVERSATIONS_STORE_FILTER_NAME)
            .into_iter()
            .collect::<Result<Vec<_>, _>>()
            .map_err(|source| backend_error(CONVERSATIONS_STORE_NAME, source))?;
        refs.extend(
            configs
                .iter()
                .map(conversations_store_ref)
                .collect::<Result<Vec<_>, _>>()
                .map_err(|error| backend_error(CONVERSATIONS_STORE_NAME, BackendError::Config(error.to_string())))?,
        );
    }
    #[cfg(feature = "openai-files")]
    refs.extend(discover_files_refs(roots, chains)?);
    Ok(refs)
}

/// Strict discovery of files catalogs.
#[cfg(feature = "openai-files")]
fn discover_files_refs(
    roots: &[String],
    chains: &HashMap<&str, &[FilterEntry]>,
) -> Result<Vec<StoreRef>, ProvisionError> {
    find_store_configs(roots, chains, FILES_FILTER_NAME)
        .into_iter()
        .map(|config| {
            let config = config.map_err(|source| backend_error(FILE_CATALOG_NAME, source))?;
            files_store_ref(&config)
                .map_err(|error| backend_error(FILE_CATALOG_NAME, BackendError::Config(error.to_string())))
        })
        .collect()
}

/// Discover stores using the Praxis server's existing permissive behavior.
///
/// Malformed nested entries and response-store references are skipped while
/// valid siblings remain discoverable. Invalid Conversations configs are logged
/// and skipped, matching the server's pre-extraction planning behavior.
#[must_use]
pub fn discover_store_refs_permissive(roots: &[String], chains: &HashMap<&str, &[FilterEntry]>) -> Vec<StoreRef> {
    #[cfg_attr(
        not(any(feature = "openai-conversations", feature = "openai-files")),
        expect(unused_mut, reason = "only the conversations and files discovery extend the refs")
    )]
    let mut refs: Vec<StoreRef> = find_store_configs(roots, chains, RESPONSE_STORE_FILTER_NAME)
        .into_iter()
        .filter_map(Result::ok)
        .filter_map(|config| response_store_ref(&config).ok())
        .collect();
    #[cfg(feature = "openai-conversations")]
    {
        refs.extend(
            find_store_configs(roots, chains, CONVERSATIONS_STORE_FILTER_NAME)
                .into_iter()
                .filter_map(Result::ok)
                .filter_map(|config| permissive_conversations_ref(&config)),
        );
    }
    #[cfg(feature = "openai-files")]
    refs.extend(
        find_store_configs(roots, chains, FILES_FILTER_NAME)
            .into_iter()
            .filter_map(Result::ok)
            .filter_map(|config| permissive_files_ref(&config)),
    );
    refs
}

/// Log and skip an invalid files config without rejecting discovery.
#[cfg(feature = "openai-files")]
fn permissive_files_ref(config: &serde_yaml::Value) -> Option<StoreRef> {
    match files_store_ref(config) {
        Ok(store_ref) => Some(store_ref),
        Err(error) => {
            tracing::error!(error = %error, "files store config could not be prepared for provisioning");
            None
        },
    }
}

/// Preserve the server's Conversations diagnostics without rejecting discovery.
#[cfg(feature = "openai-conversations")]
fn permissive_conversations_ref(config: &serde_yaml::Value) -> Option<StoreRef> {
    match conversations_store_ref(config) {
        Ok(store_ref) => Some(store_ref),
        Err(error) => {
            tracing::error!(error = %error, "conversations store config could not be prepared for provisioning");
            None
        },
    }
}

/// One store filter declaration: its provisioned [`StoreRef`] and optional reaper
/// policy (`None` when the filter sets no `ttl`).
pub type StoreDeclaration = (StoreRef, Option<ReaperPolicy>);

/// Registry name paired with a TTL-enabled reaper policy.
pub type ReaperBinding = (Arc<str>, ReaperPolicy);

/// YAML keys that select reaper retention on a store filter.
const REAPER_FILTER_FIELDS: [&str; 3] = ["ttl", "sweep_interval", "sweep_batch_size"];

/// Whether the filter YAML sets any reaper retention field.
fn filter_sets_reaper_fields(filter_config: &serde_yaml::Value) -> bool {
    REAPER_FILTER_FIELDS
        .iter()
        .any(|field| filter_config.get(field).is_some())
}

/// Pair a kept [`StoreRef`] with its reaper policy, failing closed only when the
/// operator set reaper fields and those fields (or the surrounding store config
/// needed to parse them) cannot be decoded. Incomplete filters with no reaper
/// keys stay permissive: the ref is kept with `None` and pipeline/factory
/// validation rejects them later.
fn pair_reaper_policy<E>(
    store_name: &str,
    filter_config: &serde_yaml::Value,
    store_ref: StoreRef,
    parse: impl FnOnce(&serde_yaml::Value) -> Result<Option<ReaperPolicy>, E>,
) -> Result<StoreDeclaration, ProvisionError>
where
    E: std::fmt::Display,
{
    match parse(filter_config) {
        Ok(policy) => Ok((store_ref, policy)),
        Err(error) if filter_sets_reaper_fields(filter_config) => {
            Err(backend_error(store_name, BackendError::Config(error.to_string())))
        },
        Err(_) => Ok((store_ref, None)),
    }
}

/// Discover response-store declarations with paired reaper policies.
///
/// # Errors
///
/// Returns [`ProvisionError`] when a kept declaration sets reaper fields that
/// fail to parse.
fn discover_response_declarations_permissive(
    roots: &[String],
    chains: &HashMap<&str, &[FilterEntry]>,
) -> Result<Vec<StoreDeclaration>, ProvisionError> {
    let mut declarations = Vec::new();
    for config in find_store_configs(roots, chains, RESPONSE_STORE_FILTER_NAME)
        .into_iter()
        .filter_map(Result::ok)
    {
        let Ok(store_ref) = response_store_ref(&config) else {
            continue;
        };
        declarations.push(pair_reaper_policy(
            DEFAULT_STORE_NAME,
            &config,
            store_ref,
            reaper_policy_from_response_store,
        )?);
    }
    Ok(declarations)
}

/// Discover conversations-store declarations with paired reaper policies.
///
/// # Errors
///
/// Returns [`ProvisionError`] when a kept declaration sets reaper fields that
/// fail to parse.
#[cfg(feature = "openai-conversations")]
fn discover_conversations_declarations_permissive(
    roots: &[String],
    chains: &HashMap<&str, &[FilterEntry]>,
) -> Result<Vec<StoreDeclaration>, ProvisionError> {
    let mut declarations = Vec::new();
    for config in find_store_configs(roots, chains, CONVERSATIONS_STORE_FILTER_NAME)
        .into_iter()
        .filter_map(Result::ok)
    {
        // Conversations store-ref extraction parses the full filter config,
        // including ttl, so a malformed reaper field fails before pairing.
        // Propagate that as a reaper config error; keep skipping incomplete
        // filters that set no reaper keys.
        let store_ref = match conversations_store_ref(&config) {
            Ok(store_ref) => store_ref,
            Err(error) if filter_sets_reaper_fields(&config) => {
                return Err(backend_error(
                    CONVERSATIONS_STORE_NAME,
                    BackendError::Config(error.to_string()),
                ));
            },
            Err(error) => {
                tracing::error!(
                    error = %error,
                    "conversations store config could not be prepared for provisioning"
                );
                continue;
            },
        };
        declarations.push(pair_reaper_policy(
            CONVERSATIONS_STORE_NAME,
            &config,
            store_ref,
            reaper_policy_from_conversations,
        )?);
    }
    Ok(declarations)
}

/// Discover store declarations with a reaper policy paired to each ref.
///
/// Walks the same filters as [`discover_store_refs_permissive`]. For every
/// declaration that yields a [`StoreRef`], also parses the reaper policy from
/// that filter's YAML. When the operator set `ttl` / `sweep_interval` /
/// `sweep_batch_size` and those fields fail to parse, the error is returned —
/// it is not treated as an unset `ttl`. Nested or response-store entries that
/// cannot produce a store ref are still skipped. Incomplete filters that set no
/// reaper keys keep their ref with `None` so permissive sibling discovery is
/// unchanged. The raw filter YAML is parsed here before ttl fields are stripped
/// from the forwarded [`StoreRef`] config.
///
/// # Errors
///
/// Returns [`ProvisionError`] when a discoverable store filter sets reaper
/// fields that fail to parse (for example a malformed `ttl` duration).
pub fn discover_store_declarations_permissive(
    roots: &[String],
    chains: &HashMap<&str, &[FilterEntry]>,
) -> Result<Vec<StoreDeclaration>, ProvisionError> {
    #[cfg_attr(
        not(any(feature = "openai-conversations", feature = "openai-files")),
        expect(
            unused_mut,
            reason = "only the conversations and files discovery extend the declarations"
        )
    )]
    let mut declarations = discover_response_declarations_permissive(roots, chains)?;
    #[cfg(feature = "openai-conversations")]
    declarations.extend(discover_conversations_declarations_permissive(roots, chains)?);
    // A files catalog has no reaper policy yet.
    #[cfg(feature = "openai-files")]
    declarations.extend(
        find_store_configs(roots, chains, FILES_FILTER_NAME)
            .into_iter()
            .filter_map(Result::ok)
            .filter_map(|config| permissive_files_ref(&config))
            .map(|store_ref| (store_ref, None)),
    );
    Ok(declarations)
}

/// Discover reaper policy bindings reachable from the selected root chains.
///
/// Returns one [`ReaperBinding`] for each store filter that declares a `ttl`,
/// keyed by the registry name the backend is provisioned under
/// ([`DEFAULT_STORE_NAME`] or [`CONVERSATIONS_STORE_NAME`]). Store filters
/// without a `ttl` contribute nothing. Derived from
/// [`discover_store_declarations_permissive`] so each binding pairs with a
/// kept store ref; a malformed reaper field on a discoverable filter fails
/// rather than being counted as unset.
///
/// # Errors
///
/// Returns [`ProvisionError`] when a discoverable store filter sets reaper
/// fields that fail to parse.
pub fn discover_reaper_bindings_permissive(
    roots: &[String],
    chains: &HashMap<&str, &[FilterEntry]>,
) -> Result<Vec<ReaperBinding>, ProvisionError> {
    Ok(discover_store_declarations_permissive(roots, chains)?
        .into_iter()
        .filter_map(|(store_ref, policy)| policy.map(|policy| (store_ref.name, policy)))
        .collect())
}

/// Extract reaper policy from a response-store filter configuration.
///
/// Parses the filter config, extracts the TTL fields, and returns a policy
/// with defaults applied when TTL is configured. Returns `None` when TTL is unset.
///
/// # Errors
///
/// Returns [`FilterError`] when the config does not parse as a valid
/// `ResponseStoreConfig`.
pub fn reaper_policy_from_response_store(
    filter_config: &serde_yaml::Value,
) -> Result<Option<ReaperPolicy>, FilterError> {
    use crate::openai::responses::store::config::ResponseStoreConfig;
    let cfg: ResponseStoreConfig = parse_filter_config(RESPONSE_STORE_FILTER_NAME, filter_config)?;
    let reaper = ReaperConfig {
        ttl: cfg.ttl,
        sweep_interval: cfg.sweep_interval,
        sweep_batch_size: cfg.sweep_batch_size,
    };
    Ok(reaper.policy())
}

/// Extract reaper policy from a conversations filter configuration.
///
/// Parses the filter config, extracts the TTL fields, and returns a policy
/// with defaults applied when TTL is configured. Returns `None` when TTL is unset.
///
/// # Errors
///
/// Returns [`FilterError`] when the config does not parse as a valid
/// `ConversationsConfig`.
#[cfg(feature = "openai-conversations")]
pub fn reaper_policy_from_conversations(
    filter_config: &serde_yaml::Value,
) -> Result<Option<ReaperPolicy>, FilterError> {
    use crate::openai::conversations::config::ConversationsConfig;
    let cfg: ConversationsConfig = parse_filter_config(CONVERSATIONS_STORE_FILTER_NAME, filter_config)?;
    let reaper = ReaperConfig {
        ttl: cfg.ttl,
        sweep_interval: cfg.sweep_interval,
        sweep_batch_size: cfg.sweep_batch_size,
    };
    Ok(reaper.policy())
}

/// Translate backend errors without adding connection material to diagnostics.
fn backend_error(name: &str, source: BackendError) -> ProvisionError {
    ProvisionError::Backend {
        name: Arc::from(name),
        source,
    }
}

/// Response-filter-only options the backend factory never sees, including the
/// TTL fields consumed by the reaper. They are stripped before dispatch.
const RESPONSE_FILTER_ONLY_FIELDS: [&str; 6] = [
    "backend",
    "max_event_count",
    "max_event_bytes",
    "ttl",
    "sweep_interval",
    "sweep_batch_size",
];

/// Remove response-filter options before passing configuration to a factory.
fn response_store_ref(filter_config: &serde_yaml::Value) -> Result<StoreRef, ProvisionError> {
    let mapping_error = || {
        backend_error(
            DEFAULT_STORE_NAME,
            BackendError::Config("response store must be a mapping".to_owned()),
        )
    };
    let backend = filter_config
        .get("backend")
        .and_then(serde_yaml::Value::as_str)
        .ok_or_else(|| {
            backend_error(
                DEFAULT_STORE_NAME,
                BackendError::Config("response store requires a backend".to_owned()),
            )
        })?;
    let mut config = serde_json::to_value(filter_config).map_err(|_error| mapping_error())?;
    let object = config.as_object_mut().ok_or_else(mapping_error)?;
    for field in RESPONSE_FILTER_ONLY_FIELDS {
        object.remove(field);
    }
    normalize_sqlite_factory_config(backend, &mut config);
    Ok(StoreRef {
        name: Arc::from(DEFAULT_STORE_NAME),
        backend_id: Arc::from(backend),
        config,
    })
}

/// Let the Conversations API own its table defaults and placeholder table.
#[cfg(feature = "openai-conversations")]
fn conversations_store_ref(filter_config: &serde_yaml::Value) -> Result<StoreRef, FilterError> {
    let (backend, mut config) = conversations_store_ref_config(filter_config)?;
    normalize_sqlite_factory_config(&backend, &mut config);
    Ok(StoreRef {
        name: Arc::from(CONVERSATIONS_STORE_NAME),
        backend_id: Arc::from(backend),
        config,
    })
}

/// Build the file catalog ref; the `catalog` backend key selects the factory id.
#[cfg(feature = "openai-files")]
fn files_store_ref(filter_config: &serde_yaml::Value) -> Result<StoreRef, FilterError> {
    Ok(StoreRef {
        name: Arc::from(FILE_CATALOG_NAME),
        backend_id: Arc::from(files_catalog_backend_id(filter_config)?),
        config: files_store_ref_config(filter_config)?,
    })
}

/// Remove accepted no-op `PostgreSQL` fields before dispatching to SQLite.
///
/// Table-name ASCII case is left untouched here so coalesce can prefer an
/// exact `conversations_table` spelling when case-fold makes a second
/// Responses listener eligible. [`combined_config`] folds conversations/items
/// for pool identity while keeping `responses_table` exact.
fn normalize_sqlite_factory_config(backend: &str, config: &mut Value) {
    if backend != "sqlite" {
        return;
    }
    let Some(object) = config.as_object_mut() else {
        return;
    };
    for field in ["ssl_mode", "ssl_root_cert", "ssl_client_cert", "ssl_client_key"] {
        if object.get(field).is_some_and(Value::is_null) {
            object.remove(field);
        }
    }
    for field in ["require_certificate_authentication", "allow_private_database_url"] {
        if object.get(field).and_then(Value::as_bool) == Some(false) {
            object.remove(field);
        }
    }
}

/// Resolve an injected backend factory for one reference.
fn factory_for<'a>(
    store_ref: &StoreRef,
    factories: &HashMap<&str, &'a dyn StoreBackendFactory>,
) -> Result<&'a dyn StoreBackendFactory, ProvisionError> {
    factories
        .get(store_ref.backend_id.as_ref())
        .copied()
        .ok_or_else(|| ProvisionError::UnknownBackend {
            name: Arc::clone(&store_ref.name),
            backend_id: Arc::clone(&store_ref.backend_id),
        })
}

/// Compare connection identity while letting the factory normalize defaults.
#[cfg(feature = "openai-conversations")]
fn connection_key(
    store_ref: &StoreRef,
    factory: &dyn StoreBackendFactory,
) -> Result<EffectiveConfigKey, ProvisionError> {
    let mut config = store_ref.config.clone();
    let object = config.as_object_mut().ok_or_else(|| {
        backend_error(
            &store_ref.name,
            BackendError::Config("store config must be an object".to_owned()),
        )
    })?;
    for (field, table) in [
        ("responses_table", "shared_responses"),
        ("conversations_table", "shared_conversations"),
        ("items_table", "shared_items"),
    ] {
        object.insert(field.to_owned(), Value::String(table.to_owned()));
    }
    factory
        .effective_key(&config)
        .map_err(|source| backend_error(&store_ref.name, source))
}

/// Ask a ref's own factory for the SQL objects its config creates.
fn inventory(
    store_ref: &StoreRef,
    factory: &dyn StoreBackendFactory,
) -> Result<Option<Vec<SchemaObject>>, ProvisionError> {
    factory
        .schema_objects(&store_ref.config)
        .map_err(|source| backend_error(&store_ref.name, source))
}

/// Allow repeated DDL of the same kind, never a different schema shape.
fn validate_objects(name: &str, first: &[SchemaObject], second: &[SchemaObject]) -> Result<(), ProvisionError> {
    for first in first {
        for second in second {
            if first.kind != second.kind && first.name.eq_ignore_ascii_case(&second.name) {
                return Err(backend_error(
                    name,
                    BackendError::Config(format!(
                        "Store configurations target the same SQL namespace, but {} collides with {}; configure distinct responses_table, conversations_table, items_table, and files_table names",
                        first.kind, second.kind
                    )),
                ));
            }
        }
    }
    Ok(())
}

/// Form a combined table set only when non-table identities also match.
///
/// On SQLite, `conversations_table` values that differ only by ASCII case
/// identify the same table, so they still coalesce (private in-memory SQLite
/// would otherwise allocate two databases for one logical conversation). Other
/// backends keep exact spelling — `PostgreSQL` store configs require lowercase
/// identifiers, so ASCII-fold match/rewrite must not apply outside SQLite.
///
/// Schema-object collisions are not checked here. Speculative pairings still
/// participate in candidate enumeration so ambiguous topologies stay
/// unpromoted; [`coalesce_compatible_filter_refs`] rejects collisions only when
/// a uniquely selected pairing is about to be written back.
#[cfg(feature = "openai-conversations")]
fn combined_config(
    response: &StoreRef,
    conversation: &StoreRef,
    factories: &HashMap<&str, &dyn StoreBackendFactory>,
) -> Result<Option<Value>, ProvisionError> {
    if response.backend_id != conversation.backend_id {
        return Ok(None);
    }
    let Some(factory) = factories.get(response.backend_id.as_ref()).copied() else {
        return Ok(None);
    };
    let fold_ascii_case = response.backend_id.as_ref() == "sqlite";
    if connection_key(response, factory)? != connection_key(conversation, factory)?
        || !same_conversations_table(
            fold_ascii_case,
            response.config.get("conversations_table"),
            conversation.config.get("conversations_table"),
        )
    {
        return Ok(None);
    }
    let Some(items_value) = conversation.config.get("items_table") else {
        return Ok(None);
    };
    let mut combined = response.config.clone();
    let Some(object) = combined.as_object_mut() else {
        return Ok(None);
    };
    if fold_ascii_case {
        // Fold conversations/items so case-only Conversations spellings coalesce.
        // Keep responses_table exact so independently configured pairs that differ
        // only by Responses table case keep distinct private pools.
        ascii_lowercase_table_fields(object, &["conversations_table"]);
        object.insert("items_table".to_owned(), ascii_lowercase_value(items_value));
    } else {
        object.insert("items_table".to_owned(), items_value.clone());
    }
    Ok(Some(combined))
}

/// Lowercase string table-name fields in place; leave non-strings untouched.
#[cfg(feature = "openai-conversations")]
fn ascii_lowercase_table_fields(object: &mut serde_json::Map<String, Value>, fields: &[&str]) {
    for field in fields {
        if let Some(name) = object.get(*field).and_then(Value::as_str) {
            let canonical = name.to_ascii_lowercase();
            if canonical != name {
                object.insert((*field).to_owned(), Value::String(canonical));
            }
        }
    }
}

/// Lowercase a string [`Value`]; clone other JSON types unchanged.
#[cfg(feature = "openai-conversations")]
fn ascii_lowercase_value(value: &Value) -> Value {
    match value.as_str() {
        Some(name) => Value::String(name.to_ascii_lowercase()),
        None => value.clone(),
    }
}

/// True when both values name the same conversation table for coalescing.
///
/// When `fold_ascii_case` is set (SQLite), strings match ignoring ASCII case so
/// private-memory refs that differ only by case still share a backend. Other
/// backends compare spellings exactly. Non-strings keep exact [`Value`] equality.
#[cfg(feature = "openai-conversations")]
fn same_conversations_table(fold_ascii_case: bool, left: Option<&Value>, right: Option<&Value>) -> bool {
    match (left.and_then(Value::as_str), right.and_then(Value::as_str)) {
        (Some(a), Some(b)) if fold_ascii_case => a.eq_ignore_ascii_case(b),
        (Some(a), Some(b)) => a == b,
        _ => left == right,
    }
}

/// True when conversation table names match with exact ASCII case (or both absent).
#[cfg(feature = "openai-conversations")]
fn exact_conversations_table(left: Option<&Value>, right: Option<&Value>) -> bool {
    match (left.and_then(Value::as_str), right.and_then(Value::as_str)) {
        (Some(a), Some(b)) => a == b,
        (None, None) => true,
        _ => false,
    }
}

/// One compatible pairing and its complete factory-normalized identity.
#[cfg(feature = "openai-conversations")]
struct CombinedCandidate {
    /// Responses location in the caller's plans.
    response: StoreRefLocation,
    /// Conversations location in the caller's plans.
    conversation: StoreRefLocation,
    /// Shared backend factory identifier.
    backend_id: Arc<str>,
    /// Effective key for the combined table set.
    effective: EffectiveConfigKey,
    /// Combined factory configuration.
    config: Value,
    /// True when `conversations_table` matched with exact ASCII case.
    ///
    /// Case-folded pairing can make a second Responses listener eligible. Prefer
    /// an exact spelling so an unambiguous exact binding is not dropped.
    exact_conversations_table: bool,
}

/// Find references with one registry name across every plan.
#[cfg(feature = "openai-conversations")]
fn named_refs<'a, P: AsRef<[StoreRef]>>(plans: &'a [P], name: &'a str) -> Vec<(StoreRefLocation, &'a StoreRef)> {
    plans
        .iter()
        .enumerate()
        .flat_map(|(plan_index, plan)| {
            plan.as_ref()
                .iter()
                .enumerate()
                .filter_map(move |(ref_index, store_ref)| {
                    (store_ref.name.as_ref() == name).then_some(((plan_index, ref_index), store_ref))
                })
        })
        .collect()
}

/// Build all compatible pairings; ambiguous pairings remain unpromoted.
#[cfg(feature = "openai-conversations")]
fn combined_candidates<P: AsRef<[StoreRef]>>(
    plans: &[P],
    factories: &HashMap<&str, &dyn StoreBackendFactory>,
) -> Result<Vec<CombinedCandidate>, ProvisionError> {
    let response_refs = named_refs(plans, DEFAULT_STORE_NAME);
    let conversation_refs = named_refs(plans, CONVERSATIONS_STORE_NAME);
    let mut candidates = Vec::new();
    for &(response, response_ref) in &response_refs {
        for &(conversation, conversation_ref) in &conversation_refs {
            if let Some(config) = combined_config(response_ref, conversation_ref, factories)? {
                let effective = factory_for(response_ref, factories)?
                    .effective_key(&config)
                    .map_err(|source| backend_error(&response_ref.name, source))?;
                candidates.push(CombinedCandidate {
                    response,
                    conversation,
                    backend_id: Arc::clone(&response_ref.backend_id),
                    effective,
                    config,
                    exact_conversations_table: exact_conversations_table(
                        response_ref.config.get("conversations_table"),
                        conversation_ref.config.get("conversations_table"),
                    ),
                });
            }
        }
    }
    Ok(candidates)
}

/// Preferred pairings for one location when they all imply the same combined key.
///
/// Prefer exact `conversations_table` spellings on both Responses and Conversations
/// when any exist, so case-folded extras cannot erase unambiguous exact pairs
/// (including two exact pairs that differ only by ASCII case).
#[cfg(feature = "openai-conversations")]
fn preferred_candidates<'a>(
    candidates: &'a [CombinedCandidate],
    location: StoreRefLocation,
    name: &str,
) -> Option<Vec<&'a CombinedCandidate>> {
    let eligible: Vec<&'a CombinedCandidate> = candidates
        .iter()
        .filter(|candidate| match name {
            DEFAULT_STORE_NAME => candidate.response == location,
            CONVERSATIONS_STORE_NAME => candidate.conversation == location,
            _ => false,
        })
        .collect();
    let exact: Vec<_> = eligible
        .iter()
        .copied()
        .filter(|candidate| candidate.exact_conversations_table)
        .collect();
    let preferred = if exact.is_empty() { eligible } else { exact };
    let first = preferred.first().copied()?;
    preferred
        .iter()
        .all(|candidate| candidate.backend_id == first.backend_id && candidate.effective == first.effective)
        .then_some(preferred)
}

/// True when both sides' preferred groups agree on this candidate's combined key.
#[cfg(feature = "openai-conversations")]
fn counterparts_agree_on_key(candidates: &[CombinedCandidate], candidate: &CombinedCandidate) -> bool {
    let Some(response) = preferred_candidates(candidates, candidate.response, DEFAULT_STORE_NAME)
        .and_then(|preferred| preferred.first().copied())
    else {
        return false;
    };
    let Some(conversation) = preferred_candidates(candidates, candidate.conversation, CONVERSATIONS_STORE_NAME)
        .and_then(|preferred| preferred.first().copied())
    else {
        return false;
    };
    response.backend_id == candidate.backend_id
        && response.effective == candidate.effective
        && conversation.backend_id == candidate.backend_id
        && conversation.effective == candidate.effective
}

/// Require both registry references to select the same combined backend.
///
/// When several preferred pairings share one key, pick one whose counterparts
/// also prefer that key so listener order cannot strand a case-folded Responses
/// ref on a separate private pool.
#[cfg(feature = "openai-conversations")]
fn mutually_selected_candidate<'a>(
    candidates: &'a [CombinedCandidate],
    location: StoreRefLocation,
    name: &str,
) -> Option<&'a CombinedCandidate> {
    preferred_candidates(candidates, location, name)?
        .into_iter()
        .find(|candidate| counterparts_agree_on_key(candidates, candidate))
}

/// Promote compatible Responses/Conversations stores across registry plans.
///
/// Returns promoted locations so a reload owner can preserve active cache keys
/// only for the remaining references. No backend is opened here.
///
/// # Errors
///
/// Returns an error when a uniquely selected combined configuration has
/// colliding SQL object names, or when a backend rejects the configuration.
#[cfg(feature = "openai-conversations")]
pub fn coalesce_compatible_filter_refs<P: AsRef<[StoreRef]> + AsMut<[StoreRef]>>(
    plans: &mut [P],
    factories: &HashMap<&str, &dyn StoreBackendFactory>,
) -> Result<HashSet<StoreRefLocation>, ProvisionError> {
    let candidates = combined_candidates(plans, factories)?;
    let mut promoted = HashSet::new();
    // Validate each uniquely selected pairing once; Responses and Conversations
    // both promote the same candidate and must not re-run the inventory check.
    let mut validated_pairs = HashSet::new();
    for (plan_index, plan) in plans.iter_mut().enumerate() {
        for (ref_index, store_ref) in plan.as_mut().iter_mut().enumerate() {
            if let Some(candidate) = mutually_selected_candidate(&candidates, (plan_index, ref_index), &store_ref.name)
            {
                let pair = (candidate.response, candidate.conversation);
                if validated_pairs.insert(pair)
                    && let Some(objects) = factory_for(store_ref, factories)?
                        .schema_objects(&candidate.config)
                        .map_err(|source| backend_error(DEFAULT_STORE_NAME, source))?
                {
                    validate_objects(DEFAULT_STORE_NAME, &objects, &objects)?;
                }
                store_ref.config.clone_from(&candidate.config);
                promoted.insert((plan_index, ref_index));
            }
        }
    }
    Ok(promoted)
}

/// Reject incompatible table or index names in the final SQL namespace plan.
///
/// # Errors
///
/// Returns a configuration error for generated-object collisions or invalid backends.
pub fn validate_sql_namespace_collisions<P: AsRef<[StoreRef]>>(
    plans: &[P],
    factories: &HashMap<&str, &dyn StoreBackendFactory>,
) -> Result<(), ProvisionError> {
    let refs: Vec<&StoreRef> = plans.iter().flat_map(AsRef::as_ref).collect();
    for (index, first) in refs.iter().enumerate() {
        let factory = factory_for(first, factories)?;
        let Some(objects) = inventory(first, factory)? else {
            continue;
        };
        validate_objects(&first.name, &objects, &objects)?;
        let Some(namespace) = namespace_key(first, factory)? else {
            continue;
        };
        for second in refs.iter().skip(index + 1) {
            let second_factory = factory_for(second, factories)?;
            if namespace_key(second, second_factory)?.as_ref() == Some(&namespace)
                && let Some(second_objects) = inventory(second, second_factory)?
            {
                validate_objects(&first.name, &objects, &second_objects)?;
            }
        }
    }
    Ok(())
}

/// Namespace key of one ref, computed by that ref's own factory.
fn namespace_key(
    store_ref: &StoreRef,
    factory: &dyn StoreBackendFactory,
) -> Result<Option<BackendNamespaceKey>, ProvisionError> {
    factory
        .namespace_key(&store_ref.config)
        .map_err(|source| backend_error(&store_ref.name, source))
}

/// Check cross-store SQL namespace collisions using the server's existing scope.
///
/// Unknown factories and incomplete SQL inventories are left to backend/pipeline
/// validation. Single-store collision checks run when a combined pairing is
/// uniquely selected for promotion, not during speculative candidate
/// enumeration and not as an additional pass over every raw reference.
///
/// # Errors
///
/// Returns an error for overlapping incompatible schema objects or backend keys.
pub fn validate_cross_store_collisions<P: AsRef<[StoreRef]>>(
    plans: &[P],
    factories: &HashMap<&str, &dyn StoreBackendFactory>,
) -> Result<(), ProvisionError> {
    let refs: Vec<&StoreRef> = plans.iter().flat_map(AsRef::as_ref).collect();
    for (index, first) in refs.iter().enumerate() {
        let Some(factory) = factories.get(first.backend_id.as_ref()).copied() else {
            continue;
        };
        let Some(namespace) = namespace_key(first, factory)? else {
            continue;
        };
        let Some(objects) = inventory(first, factory)? else {
            continue;
        };
        for second in refs.iter().skip(index + 1) {
            let Some(second_factory) = factories.get(second.backend_id.as_ref()).copied() else {
                continue;
            };
            if namespace_key(second, second_factory)?.as_ref() == Some(&namespace)
                && let Some(second_objects) = inventory(second, second_factory)?
            {
                validate_objects(&first.name, &objects, &second_objects)?;
            }
        }
    }
    Ok(())
}

/// Reject files catalogs that share a table in one namespace but disagree on
/// the tenant quota or the byte store.
///
/// The quota is held per catalog instance, so two instances over one table
/// with different limits would each enforce their own. One table also serves
/// one bucket and prefix: the database binding row enforces that at build, and
/// this check reports it at config time with both listeners in view. This runs across all
/// plans because [`deduplicate_refs`] only collapses refs inside one listener.
///
/// # Errors
///
/// Returns a configuration error for the first conflicting pair.
#[cfg(feature = "openai-files")]
pub fn validate_files_catalog_conflicts<P: AsRef<[StoreRef]>>(
    plans: &[P],
    factories: &HashMap<&str, &dyn StoreBackendFactory>,
) -> Result<(), ProvisionError> {
    let refs: Vec<&StoreRef> = plans
        .iter()
        .flat_map(AsRef::as_ref)
        .filter(|store_ref| store_ref.name.as_ref() == FILE_CATALOG_NAME)
        .collect();
    for (index, first) in refs.iter().enumerate() {
        let Some(namespace) = namespace_key(first, factory_for(first, factories)?)? else {
            continue;
        };
        for second in refs.iter().skip(index + 1) {
            if catalog_field(first, "files_table") != catalog_field(second, "files_table") {
                continue;
            }
            let conflict = catalog_conflict(first, second);
            if let Some(what) = conflict
                && namespace_key(second, factory_for(second, factories)?)?.as_ref() == Some(&namespace)
            {
                return Err(backend_error(
                    &first.name,
                    BackendError::Config(format!(
                        "files catalogs share one files_table but configure a different {what}"
                    )),
                ));
            }
        }
    }
    Ok(())
}

/// Names the first setting two refs to the same files table disagree on, or `None` if they match.
#[cfg(feature = "openai-files")]
fn catalog_conflict(first: &StoreRef, second: &StoreRef) -> Option<&'static str> {
    [
        ("tenant_quota_bytes", "tenant_quota_bytes"),
        ("store_id", "store bucket or prefix"),
    ]
    .into_iter()
    .find(|(field, _)| catalog_field(first, field) != catalog_field(second, field))
    .map(|(_, what)| what)
}

/// One field of a files ref's config.
#[cfg(feature = "openai-files")]
fn catalog_field<'a>(store_ref: &'a StoreRef, field: &str) -> Option<&'a Value> {
    store_ref.config.get(field)
}

/// Collapse repeated bindings within one registry, rejecting different identities.
///
/// # Errors
///
/// Returns an error for unknown backends, invalid configs or conflicting bindings.
pub fn deduplicate_refs(
    context: &str,
    refs: &mut Vec<StoreRef>,
    factories: &HashMap<&str, &dyn StoreBackendFactory>,
) -> Result<(), ProvisionError> {
    let mut bound = HashMap::new();
    let mut unique = Vec::with_capacity(refs.len());
    for store_ref in refs.drain(..) {
        let factory = factory_for(&store_ref, factories)?;
        let key = (
            Arc::clone(&store_ref.backend_id),
            factory
                .effective_key(&store_ref.config)
                .map_err(|source| backend_error(&store_ref.name, source))?,
        );
        if let Some(existing) = bound.get(&store_ref.name) {
            if existing != &key {
                return Err(backend_error(
                    &store_ref.name,
                    BackendError::Config(format!(
                        "{context} configures conflicting stores for registry name '{}'",
                        store_ref.name
                    )),
                ));
            }
        } else {
            bound.insert(Arc::clone(&store_ref.name), key);
            unique.push(store_ref);
        }
    }
    *refs = unique;
    Ok(())
}

#[cfg(test)]
#[expect(clippy::expect_used, clippy::indexing_slicing, reason = "tests")]
mod tests {
    use async_trait::async_trait;
    use praxis_ai_store::{EffectiveConfigKey, ProvisionedBackend};
    use serde_json::json;

    use super::*;

    #[test]
    fn permissive_discovery_keeps_valid_nested_siblings() {
        let filters: Vec<FilterEntry> = serde_yaml::from_str(
            "- filter: openai_responses_store\n  backend: 7\n- filter: iterative_request_router\n  steps:\n    - filters: malformed\n    - filters: [7, {filter: openai_responses_store, backend: sqlite, database_url: 'sqlite::memory:'}]",
        ).expect("mixed filter chain");
        let chains = HashMap::from([("main", filters.as_slice())]);
        let roots = ["main".to_owned()];
        let refs = discover_store_refs_permissive(&roots, &chains);
        assert_eq!(refs.len(), 1);
        assert_eq!(refs[0].backend_id.as_ref(), "sqlite");
        assert!(
            discover_store_refs(&roots, &chains).is_err(),
            "strict discovery still rejects malformed filters"
        );
    }

    #[test]
    fn permissive_discovery_skips_invalid_response_references() {
        let filters: Vec<FilterEntry> =
            serde_yaml::from_str("[{filter: openai_responses_store}]").expect("filter chain");
        let chains = HashMap::from([("main", filters.as_slice())]);
        let roots = ["main".to_owned()];
        assert!(discover_store_refs_permissive(&roots, &chains).is_empty());
        assert!(discover_store_refs(&roots, &chains).is_err());
    }

    #[test]
    fn paired_discovery_rejects_malformed_ttl_on_kept_ref() {
        let filters: Vec<FilterEntry> = serde_yaml::from_str(
            "- filter: openai_responses_store\n  backend: sqlite\n  database_url: 'sqlite::memory:'\n  \
             responses_table: responses\n  conversations_table: conversations\n  ttl: 1h\n\
             - filter: openai_responses_store\n  backend: sqlite\n  database_url: 'sqlite::memory:'\n  \
             responses_table: responses\n  conversations_table: conversations\n  ttl: 1hr30",
        )
        .expect("filter chain");
        let chains = HashMap::from([("main", filters.as_slice())]);
        let roots = ["main".to_owned()];
        let error = discover_store_declarations_permissive(&roots, &chains)
            .expect_err("malformed ttl on a kept store ref must fail paired discovery");
        let text = error.to_string();
        assert!(
            !text.contains("must retain their rows"),
            "malformed ttl must not look like enabled-vs-unset: {error}"
        );
        assert!(
            text.contains("ttl") || text.contains("duration") || text.contains("1hr30"),
            "parse-related error expected: {error}"
        );
    }

    #[test]
    #[cfg(feature = "openai-conversations")]
    fn paired_discovery_rejects_malformed_ttl_on_conversations_ref() {
        let filters: Vec<FilterEntry> = serde_yaml::from_str(
            "- filter: openai_conversations\n  backend: sqlite\n  database_url: 'sqlite::memory:'\n  \
             conversations_table: conversations\n  items_table: items\n  ttl: 1hr30",
        )
        .expect("filter chain");
        let chains = HashMap::from([("main", filters.as_slice())]);
        let roots = ["main".to_owned()];
        let error = discover_store_declarations_permissive(&roots, &chains)
            .expect_err("malformed ttl on conversations must fail closed as a reaper config error");
        let text = error.to_string();
        assert!(
            !text.contains("must retain their rows"),
            "malformed conversations ttl must not look like enabled-vs-unset: {error}"
        );
        assert!(
            text.contains("ttl") || text.contains("duration") || text.contains("1hr30"),
            "parse-related reaper config error expected: {error}"
        );
    }

    #[test]
    fn paired_discovery_pairs_unset_and_enabled_ttl() {
        let filters: Vec<FilterEntry> = serde_yaml::from_str(
            "- filter: openai_responses_store\n  backend: sqlite\n  database_url: 'sqlite::memory:'\n  \
             responses_table: responses\n  conversations_table: conversations\n\
             - filter: openai_responses_store\n  backend: sqlite\n  database_url: 'sqlite::memory:'\n  \
             responses_table: responses\n  conversations_table: conversations\n  ttl: 1h",
        )
        .expect("filter chain");
        let chains = HashMap::from([("main", filters.as_slice())]);
        let roots = ["main".to_owned()];
        let declarations = discover_store_declarations_permissive(&roots, &chains).expect("valid configs");
        assert_eq!(declarations.len(), 2);
        assert!(declarations[0].1.is_none());
        assert!(declarations[1].1.is_some());
    }

    #[cfg(feature = "openai-conversations")]
    #[test]
    fn permissive_discovery_skips_invalid_conversation_references() {
        let filters: Vec<FilterEntry> =
            serde_yaml::from_str("[{filter: openai_conversations, backend: unsupported}]").expect("filter chain");
        let chains = HashMap::from([("main", filters.as_slice())]);
        let roots = ["main".to_owned()];
        assert!(discover_store_refs_permissive(&roots, &chains).is_empty());
        assert!(discover_store_refs(&roots, &chains).is_err());
    }

    #[test]
    fn cross_store_validation_retains_the_server_scope() {
        let mut store_ref = reference("default", "a");
        store_ref.config["responses_table"] = json!("responses");
        store_ref.config["conversations_table"] = json!("responses");
        let plans = vec![vec![store_ref]];
        validate_cross_store_collisions(&plans, &factories()).expect("no cross-store pairs");
        assert!(validate_sql_namespace_collisions(&plans, &factories()).is_err());
    }

    #[test]
    fn cross_store_validation_leaves_incomplete_inventories_to_backend_validation() {
        let mut response = reference("default", "a");
        response.config["responses_table"] = json!("responses");
        let mut conversation = reference("conversations", "a");
        conversation.config["responses_table"] = json!("unused");
        conversation.config["conversations_table"] = json!("conversations");
        conversation.config["items_table"] = json!("responses");
        let plans = vec![vec![response, conversation]];
        validate_cross_store_collisions(&plans, &factories()).expect("incomplete inventory is not newly rejected");
        validate_sql_namespace_collisions(&plans, &factories()).expect("no inventory, no check");
    }

    #[test]
    fn cross_store_created_at_index_collides_with_other_store_table() {
        // Store A's responses_table generates `idx_responses_a_created_at`. Store B,
        // sharing the same database, configures a table literally named that index.
        // Cross-store validation must reject this before provisioning fails at the
        // database with "there is already an index named idx_responses_a_created_at",
        // even with TTL disabled (the created_at indexes are always generated).
        let mut first = reference("default", "a");
        first.config["responses_table"] = json!("responses_a");
        first.config["conversations_table"] = json!("conversations_a");
        let mut second = reference("conversations", "a");
        second.config["responses_table"] = json!("idx_responses_a_created_at");
        second.config["conversations_table"] = json!("conversations_b");
        let plans = vec![vec![first, second]];
        assert!(
            validate_cross_store_collisions(&plans, &factories()).is_err(),
            "a table that shadows another store's generated created_at index must be rejected"
        );
    }

    #[test]
    fn stateless_chains_require_no_backend() {
        let filters: Vec<FilterEntry> = serde_yaml::from_str("[{filter: request_id}]").expect("stateless chain");
        let chains = HashMap::from([("main", filters.as_slice())]);
        let mut refs = discover_store_refs(&["main".to_owned()], &chains).expect("stateless discovery");
        assert!(refs.is_empty());
        validate_sql_namespace_collisions(std::slice::from_ref(&refs), &HashMap::new()).expect("no namespace");
        deduplicate_refs("test", &mut refs, &HashMap::new()).expect("no bindings");
    }

    #[test]
    fn generated_objects_cannot_collide_inside_one_store() {
        for table in [
            "responses_events",
            "RESPONSES_PENDING_APPROVALS",
            "idx_conversations_tenant_id",
        ] {
            let mut store_ref = reference("default", "a");
            store_ref.config["responses_table"] = json!("responses");
            store_ref.config["conversations_table"] = json!("conversations");
            store_ref.config["items_table"] = json!(table);
            let objects = inventory(&store_ref, &TestFactory).expect("config").expect("inventory");
            assert!(
                validate_objects("default", &objects, &objects).is_err(),
                "generated collision: {table}"
            );
        }
    }

    #[test]
    fn sqlite_normalization_removes_only_accepted_noop_fields() {
        let mut config = json!({"ssl_mode": null, "ssl_root_cert": null,
            "ssl_client_cert": null, "ssl_client_key": null,
            "require_certificate_authentication": false, "allow_private_database_url": false,
            "database_url": "sqlite::memory:"});
        normalize_sqlite_factory_config("sqlite", &mut config);
        assert_eq!(config, json!({"database_url": "sqlite::memory:"}));
    }

    #[test]
    fn sqlite_normalization_preserves_table_name_case() {
        // Discovery must keep operator spellings so exact Conversations binding
        // preference can distinguish case-only Responses extras; folding lives
        // in effective_key / combined_config.
        let mut config = json!({
            "database_url": "sqlite::memory:",
            "responses_table": "Responses",
            "conversations_table": "CONVERSATIONS",
            "items_table": "Items",
            "files_table": "Files",
        });
        let before = config.clone();
        normalize_sqlite_factory_config("sqlite", &mut config);
        assert_eq!(config, before);
    }

    #[test]
    fn sqlite_normalization_preserves_rejected_nondefault_fields() {
        let mut config = json!({"ssl_mode": "verify_full",
            "require_certificate_authentication": true, "allow_private_database_url": true});
        let before = config.clone();
        normalize_sqlite_factory_config("sqlite", &mut config);
        assert_eq!(config, before);
    }

    #[test]
    fn response_options_stay_out_of_backend_config() {
        let filter = serde_yaml::from_str(
            "backend: sqlite\n\
             database_url: 'sqlite::memory:'\n\
             max_event_count: 10\n\
             max_event_bytes: 1024\n\
             ttl: 7d\n\
             sweep_interval: 1h\n\
             sweep_batch_size: 500\n",
        )
        .expect("filter config");
        let store_ref = response_store_ref(&filter).expect("store reference");
        for field in [
            "backend",
            "max_event_count",
            "max_event_bytes",
            "ttl",
            "sweep_interval",
            "sweep_batch_size",
        ] {
            assert!(store_ref.config.get(field).is_none(), "filter-only option: {field}");
        }
        assert!(response_store_ref(&serde_yaml::from_str("database_url: secret").expect("config")).is_err());
    }

    #[test]
    fn deduplication_rejects_unknown_or_conflicting_bindings() {
        let mut refs = vec![reference("default", "a"), reference("default", "a")];
        deduplicate_refs("test", &mut refs, &factories()).expect("identical bindings");
        assert_eq!(refs.len(), 1);
        refs.push(reference("default", "b"));
        let error = deduplicate_refs("test", &mut refs, &factories()).expect_err("conflicting bindings");
        assert!(error.to_string().contains("conflicting stores"));
        assert!(deduplicate_refs("test", &mut vec![reference("default", "a")], &HashMap::new()).is_err());
    }

    #[test]
    fn generated_schema_collisions_require_one_namespace() {
        let mut response = reference("default", "a");
        response.config["responses_table"] = json!("responses");
        response.config["conversations_table"] = json!("conversations");
        let mut conversation = reference("conversations", "a");
        conversation.config["responses_table"] = json!("other_responses");
        conversation.config["conversations_table"] = json!("other_conversations");
        conversation.config["items_table"] = json!("RESPONSES_EVENTS");
        let mut refs = vec![response, conversation];
        assert!(validate_sql_namespace_collisions(std::slice::from_ref(&refs), &factories()).is_err());
        refs[1].config["database_url"] = json!("b");
        validate_sql_namespace_collisions(std::slice::from_ref(&refs), &factories()).expect("different namespaces");
    }

    #[cfg(feature = "openai-conversations")]
    #[test]
    fn compatible_stores_share_across_registry_plans() {
        let mut response = reference(DEFAULT_STORE_NAME, "a");
        response.config["responses_table"] = json!("responses");
        response.config["conversations_table"] = json!("conversations");
        let mut conversation = reference(CONVERSATIONS_STORE_NAME, "a");
        conversation.config["responses_table"] = json!("unused_responses");
        conversation.config["conversations_table"] = json!("conversations");
        conversation.config["items_table"] = json!("items");
        let mut plans = vec![vec![response], vec![conversation]];
        let promoted = coalesce_compatible_filter_refs(&mut plans, &factories()).expect("compatible stores");
        assert_eq!(promoted.len(), 2);
        assert_eq!(plans[0][0].config, plans[1][0].config);
        assert_eq!(plans[0][0].config["items_table"], "items");
        validate_sql_namespace_collisions(&plans, &factories()).expect("combined schema");
    }

    #[cfg(feature = "openai-conversations")]
    #[test]
    fn ascii_case_only_conversations_table_still_coalesces() {
        let mut response = reference(DEFAULT_STORE_NAME, "sqlite::memory:");
        response.config["responses_table"] = json!("responses");
        response.config["conversations_table"] = json!("Conversations");
        let mut conversation = reference(CONVERSATIONS_STORE_NAME, "sqlite::memory:");
        conversation.config["responses_table"] = json!("unused_responses");
        conversation.config["conversations_table"] = json!("CONVERSATIONS");
        conversation.config["items_table"] = json!("items");
        let mut plans = vec![vec![response], vec![conversation]];
        let promoted = coalesce_compatible_filter_refs(&mut plans, &factories()).expect("case-only table names");
        assert_eq!(promoted.len(), 2);
        assert_eq!(plans[0][0].config, plans[1][0].config);
        assert_eq!(plans[0][0].config["conversations_table"], "conversations");
        assert_eq!(plans[0][0].config["items_table"], "items");
        assert!(same_conversations_table(
            true,
            Some(&json!("conversations")),
            Some(&json!("CONVERSATIONS"))
        ));
        assert!(!same_conversations_table(
            true,
            Some(&json!("conversations")),
            Some(&json!("other_conversations"))
        ));
        assert!(!same_conversations_table(
            false,
            Some(&json!("conversations")),
            Some(&json!("CONVERSATIONS"))
        ));
    }

    #[cfg(feature = "openai-conversations")]
    #[test]
    fn postgres_case_only_conversations_table_does_not_coalesce() {
        // Non-SQLite backends must not ASCII-fold pair or lowercase-rewrite tables.
        let mut response = postgres_reference(DEFAULT_STORE_NAME, "postgres://u:p@127.0.0.1/db");
        response.config["responses_table"] = json!("responses");
        response.config["conversations_table"] = json!("conversations");
        let mut conversation = postgres_reference(CONVERSATIONS_STORE_NAME, "postgres://u:p@127.0.0.1/db");
        conversation.config["conversations_table"] = json!("CONVERSATIONS");
        conversation.config["items_table"] = json!("items");
        let mut plans = vec![vec![response, conversation]];
        let promoted = coalesce_compatible_filter_refs(&mut plans, &factories()).expect("postgres refs");
        assert!(promoted.is_empty(), "case-only postgres tables must not coalesce");
        assert_eq!(plans[0][0].config["conversations_table"], "conversations");
        assert_eq!(plans[0][1].config["conversations_table"], "CONVERSATIONS");
        assert!(plans[0][0].config.get("items_table").is_none());
    }

    #[cfg(feature = "openai-conversations")]
    #[test]
    fn postgres_exact_conversations_table_still_coalesces() {
        let mut response = postgres_reference(DEFAULT_STORE_NAME, "postgres://u:p@127.0.0.1/db");
        response.config["responses_table"] = json!("Responses");
        response.config["conversations_table"] = json!("Conversations");
        let mut conversation = postgres_reference(CONVERSATIONS_STORE_NAME, "postgres://u:p@127.0.0.1/db");
        conversation.config["conversations_table"] = json!("Conversations");
        conversation.config["items_table"] = json!("Items");
        let mut plans = vec![vec![response, conversation]];
        let promoted = coalesce_compatible_filter_refs(&mut plans, &factories()).expect("exact postgres");
        assert_eq!(promoted.len(), 2);
        assert_eq!(plans[0][0].config, plans[0][1].config);
        assert_eq!(plans[0][0].config["responses_table"], "Responses");
        assert_eq!(plans[0][0].config["conversations_table"], "Conversations");
        assert_eq!(plans[0][0].config["items_table"], "Items");
    }

    #[cfg(feature = "openai-conversations")]
    #[test]
    fn ascii_case_only_conversations_table_unifies_matching_responses_keys() {
        // Case-only conversations/items unify when responses_table spelling matches.
        // Distinct responses_table case keeps independent pair pools.
        let mut responses_a = reference(DEFAULT_STORE_NAME, "sqlite::memory:");
        responses_a.config["responses_table"] = json!("responses");
        responses_a.config["conversations_table"] = json!("conversations");
        let mut responses_b = reference(DEFAULT_STORE_NAME, "sqlite::memory:");
        responses_b.config["responses_table"] = json!("responses");
        responses_b.config["conversations_table"] = json!("CONVERSATIONS");
        let mut conversation = reference(CONVERSATIONS_STORE_NAME, "sqlite::memory:");
        conversation.config["conversations_table"] = json!("Conversations");
        conversation.config["items_table"] = json!("ITEMS");
        let mut plans = vec![vec![responses_a, conversation.clone()], vec![responses_b, conversation]];
        let promoted = coalesce_compatible_filter_refs(&mut plans, &factories()).expect("case-only keys");
        assert_eq!(promoted.len(), 4);
        assert_eq!(plans[0][0].config, plans[0][1].config);
        assert_eq!(plans[0][0].config, plans[1][0].config);
        assert_eq!(plans[0][0].config["responses_table"], "responses");
        assert_eq!(plans[0][0].config["conversations_table"], "conversations");
        assert_eq!(plans[0][0].config["items_table"], "items");
    }

    #[cfg(feature = "openai-conversations")]
    #[test]
    fn case_only_responses_table_keeps_independent_pair_pools() {
        let pair_a = vec![
            with_tables(
                reference(DEFAULT_STORE_NAME, "sqlite::memory:"),
                &[("responses_table", "Responses"), ("conversations_table", "Chat")],
            ),
            with_tables(
                reference(CONVERSATIONS_STORE_NAME, "sqlite::memory:"),
                &[("conversations_table", "Chat"), ("items_table", "items")],
            ),
        ];
        let pair_b = vec![
            with_tables(
                reference(DEFAULT_STORE_NAME, "sqlite::memory:"),
                &[("responses_table", "responses"), ("conversations_table", "chat")],
            ),
            with_tables(
                reference(CONVERSATIONS_STORE_NAME, "sqlite::memory:"),
                &[("conversations_table", "chat"), ("items_table", "items")],
            ),
        ];
        let mut plans = vec![pair_a, pair_b];
        let promoted = coalesce_compatible_filter_refs(&mut plans, &factories()).expect("pairs");
        assert_eq!(promoted.len(), 4, "each exact pair still promotes");
        assert_ne!(
            plans[0][0].config["responses_table"], plans[1][0].config["responses_table"],
            "case-only Responses pairs must keep distinct pool keys"
        );
        assert_eq!(plans[0][0].config, plans[0][1].config);
        assert_eq!(plans[1][0].config, plans[1][1].config);
    }

    #[cfg(feature = "openai-conversations")]
    #[test]
    fn exact_conversations_table_binding_wins_over_case_folded_extra_responses() {
        // Exact Conversations↔Responses binding must stay promoted when a second
        // Responses listener becomes case-fold eligible but uses another Responses table.
        let mut responses_exact = reference(DEFAULT_STORE_NAME, "sqlite::memory:");
        responses_exact.config["responses_table"] = json!("responses_a");
        responses_exact.config["conversations_table"] = json!("conversations");
        let mut responses_case = reference(DEFAULT_STORE_NAME, "sqlite::memory:");
        responses_case.config["responses_table"] = json!("responses_b");
        responses_case.config["conversations_table"] = json!("CONVERSATIONS");
        let mut conversation = reference(CONVERSATIONS_STORE_NAME, "sqlite::memory:");
        conversation.config["conversations_table"] = json!("conversations");
        conversation.config["items_table"] = json!("items");
        let mut plans = vec![vec![responses_exact, conversation.clone()], vec![responses_case]];
        let promoted = coalesce_compatible_filter_refs(&mut plans, &factories()).expect("exact binding");
        assert_eq!(
            promoted.len(),
            2,
            "only the exact Conversations↔Responses pair promotes"
        );
        assert_eq!(plans[0][0].config, plans[0][1].config);
        assert_eq!(plans[0][0].config["responses_table"], "responses_a");
        assert_eq!(plans[0][0].config["conversations_table"], "conversations");
        assert_eq!(
            plans[1][0].config.get("items_table"),
            None,
            "case-folded extra Responses listener must stay unpromoted"
        );
    }

    #[cfg(feature = "openai-conversations")]
    #[test]
    fn discovery_preserves_exact_binding_over_case_folded_extra_responses() {
        // normalize must keep spellings so exact preference survives discovery.
        let yaml = |body: &str| serde_yaml::from_str(body).expect("filter yaml");
        let responses_exact = response_store_ref(&yaml(
            "backend: sqlite\ndatabase_url: 'sqlite::memory:'\nresponses_table: responses_a\nconversations_table: conversations\n",
        ))
        .expect("exact responses");
        let responses_case = response_store_ref(&yaml(
            "backend: sqlite\ndatabase_url: 'sqlite::memory:'\nresponses_table: responses_b\nconversations_table: CONVERSATIONS\n",
        ))
        .expect("case responses");
        let conversation = conversations_store_ref(&yaml(
            "backend: sqlite\ndatabase_url: 'sqlite::memory:'\nconversations_table: conversations\nitems_table: items\n",
        ))
        .expect("conversations");
        assert_eq!(responses_case.config["conversations_table"], "CONVERSATIONS");
        let mut plans = vec![vec![responses_exact, conversation], vec![responses_case]];
        let promoted = coalesce_compatible_filter_refs(&mut plans, &factories()).expect("exact binding");
        assert_eq!(promoted.len(), 2);
        assert_eq!(plans[0][0].config["responses_table"], "responses_a");
        assert!(plans[1][0].config.get("items_table").is_none());
    }

    #[cfg(feature = "openai-conversations")]
    #[test]
    fn exact_pairings_on_both_sides_survive_case_only_siblings() {
        // Two exact pairs that differ only by ASCII case must both promote;
        // Responses-side preference is required so B does not latch onto A.
        let mut responses_a = reference(DEFAULT_STORE_NAME, "sqlite::memory:");
        responses_a.config["responses_table"] = json!("responses_a");
        responses_a.config["conversations_table"] = json!("conversations");
        let mut conversation_a = reference(CONVERSATIONS_STORE_NAME, "sqlite::memory:");
        conversation_a.config["conversations_table"] = json!("conversations");
        conversation_a.config["items_table"] = json!("items");
        let mut responses_b = reference(DEFAULT_STORE_NAME, "sqlite::memory:");
        responses_b.config["responses_table"] = json!("responses_b");
        responses_b.config["conversations_table"] = json!("CONVERSATIONS");
        let mut conversation_b = reference(CONVERSATIONS_STORE_NAME, "sqlite::memory:");
        conversation_b.config["conversations_table"] = json!("CONVERSATIONS");
        conversation_b.config["items_table"] = json!("items");
        let mut plans = vec![vec![responses_a, conversation_a], vec![responses_b, conversation_b]];
        let promoted = coalesce_compatible_filter_refs(&mut plans, &factories()).expect("exact pairs");
        assert_eq!(promoted.len(), 4, "both exact pairs must promote");
        assert_eq!(plans[0][0].config, plans[0][1].config);
        assert_eq!(plans[1][0].config, plans[1][1].config);
        assert_eq!(plans[0][0].config["responses_table"], "responses_a");
        assert_eq!(plans[1][0].config["responses_table"], "responses_b");
    }

    #[cfg(feature = "openai-conversations")]
    fn with_tables(mut store: StoreRef, tables: &[(&str, &str)]) -> StoreRef {
        for &(key, value) in tables {
            store.config[key] = json!(value);
        }
        store
    }

    #[cfg(feature = "openai-conversations")]
    fn case_folded_extra_plans(b_first: bool) -> Vec<Vec<StoreRef>> {
        let url = "sqlite::memory:";
        let pair_a = vec![
            with_tables(
                reference(DEFAULT_STORE_NAME, url),
                &[("responses_table", "responses_a"), ("conversations_table", "Chat")],
            ),
            with_tables(
                reference(CONVERSATIONS_STORE_NAME, url),
                &[("conversations_table", "Chat"), ("items_table", "items")],
            ),
        ];
        let pair_b = vec![
            with_tables(
                reference(DEFAULT_STORE_NAME, url),
                &[("responses_table", "responses_b"), ("conversations_table", "chat")],
            ),
            with_tables(
                reference(CONVERSATIONS_STORE_NAME, url),
                &[("conversations_table", "chat"), ("items_table", "items")],
            ),
        ];
        let extra = vec![with_tables(
            reference(DEFAULT_STORE_NAME, url),
            &[("responses_table", "responses_a"), ("conversations_table", "CHAT")],
        )];
        if b_first {
            vec![pair_b, pair_a, extra]
        } else {
            vec![pair_a, pair_b, extra]
        }
    }

    #[cfg(feature = "openai-conversations")]
    #[test]
    fn case_folded_extra_responses_joins_matching_pair_in_both_orders() {
        // Extra Responses (responses_a, CHAT) must join pair A regardless of whether
        // pair B is enumerated first among equal folded keys.
        for b_first in [false, true] {
            let mut plans = case_folded_extra_plans(b_first);
            let promoted = coalesce_compatible_filter_refs(&mut plans, &factories()).expect("coalesce");
            assert_eq!(promoted.len(), 5, "b_first={b_first}: both pairs plus extra");
            let extra_cfg = &plans.last().expect("extra plan")[0].config;
            assert_eq!(extra_cfg["responses_table"], "responses_a");
            assert_eq!(extra_cfg.get("items_table"), Some(&json!("items")));
            assert_eq!(
                extra_cfg["conversations_table"], "chat",
                "b_first={b_first}: extra must share pair A's folded key"
            );
        }
    }

    #[cfg(feature = "openai-conversations")]
    #[test]
    fn responses_prefers_exact_conversations_over_case_folded_extra() {
        // One Responses + exact Conversations must stay promoted when a second
        // Conversations listener is only case-fold eligible with a different items table.
        let mut responses = reference(DEFAULT_STORE_NAME, "sqlite::memory:");
        responses.config["responses_table"] = json!("responses");
        responses.config["conversations_table"] = json!("conversations");
        let mut conversation_exact = reference(CONVERSATIONS_STORE_NAME, "sqlite::memory:");
        conversation_exact.config["conversations_table"] = json!("conversations");
        conversation_exact.config["items_table"] = json!("items_a");
        let mut conversation_case = reference(CONVERSATIONS_STORE_NAME, "sqlite::memory:");
        conversation_case.config["conversations_table"] = json!("CONVERSATIONS");
        conversation_case.config["items_table"] = json!("items_b");
        let mut plans = vec![vec![responses, conversation_exact], vec![conversation_case]];
        let promoted = coalesce_compatible_filter_refs(&mut plans, &factories()).expect("exact pair");
        assert_eq!(promoted.len(), 2);
        assert_eq!(plans[0][0].config, plans[0][1].config);
        assert_eq!(plans[0][0].config["items_table"], "items_a");
        assert_eq!(plans[1][0].config.get("items_table"), Some(&json!("items_b")));
        assert!(
            plans[1][0].config.get("responses_table").is_none(),
            "case-folded Conversations must stay unpromoted"
        );
    }

    #[cfg(feature = "openai-conversations")]
    #[test]
    fn different_connection_options_do_not_share_backends() {
        let mut response = reference(DEFAULT_STORE_NAME, "a");
        response.config["conversations_table"] = json!("conversations");
        let mut conversation = reference(CONVERSATIONS_STORE_NAME, "a");
        conversation.config["conversations_table"] = json!("conversations");
        conversation.config["items_table"] = json!("items");
        conversation.config["pool"] = json!({"max_connections": 2});
        let mut plans = vec![vec![response, conversation]];
        assert!(
            coalesce_compatible_filter_refs(&mut plans, &factories())
                .expect("valid refs")
                .is_empty()
        );
    }

    #[cfg(feature = "openai-conversations")]
    #[test]
    fn unselected_pair_schema_collision_does_not_reject_ambiguous_plans() {
        // Two Responses tables share one Conversations declaration. Naming
        // items_table like responses_a collides only in that speculative pair;
        // ambiguity must keep every reference unpromoted instead of failing.
        let mut responses_a = reference(DEFAULT_STORE_NAME, "sqlite::memory:");
        responses_a.config["responses_table"] = json!("responses_a");
        responses_a.config["conversations_table"] = json!("conversations");
        let mut responses_b = reference(DEFAULT_STORE_NAME, "sqlite::memory:");
        responses_b.config["responses_table"] = json!("responses_b");
        responses_b.config["conversations_table"] = json!("conversations");
        let mut conversation = reference(CONVERSATIONS_STORE_NAME, "sqlite::memory:");
        conversation.config["conversations_table"] = json!("conversations");
        conversation.config["items_table"] = json!("responses_a");
        let mut plans = vec![vec![responses_a, conversation.clone()], vec![responses_b, conversation]];

        let promoted = coalesce_compatible_filter_refs(&mut plans, &factories()).expect("ambiguous plans");
        assert!(
            promoted.is_empty(),
            "colliding speculative pair must not uniquely select"
        );
    }

    #[cfg(feature = "openai-conversations")]
    #[test]
    fn selected_pair_schema_collision_still_rejects() {
        let mut response = reference(DEFAULT_STORE_NAME, "sqlite::memory:");
        response.config["responses_table"] = json!("responses_a");
        response.config["conversations_table"] = json!("conversations");
        let mut conversation = reference(CONVERSATIONS_STORE_NAME, "sqlite::memory:");
        conversation.config["conversations_table"] = json!("conversations");
        conversation.config["items_table"] = json!("responses_a");
        let mut plans = vec![vec![response, conversation]];

        let error = coalesce_compatible_filter_refs(&mut plans, &factories())
            .expect_err("uniquely selected colliding pair must fail");
        assert!(
            error.to_string().contains("responses_table collides with items_table"),
            "collision owners: {error}"
        );
    }

    /// Offline factory comparing normalized configuration without opening a pool.
    struct TestFactory;

    #[async_trait]
    impl StoreBackendFactory for TestFactory {
        fn backend_id(&self) -> &str {
            "sqlite"
        }

        fn effective_key(&self, config: &Value) -> Result<EffectiveConfigKey, BackendError> {
            if config.get("database_url").and_then(Value::as_str).is_none() {
                return Err(BackendError::Config("missing database_url".to_owned()));
            }
            let fields: std::collections::BTreeMap<_, _> = config.as_object().expect("config object").iter().collect();
            Ok(EffectiveConfigKey::new(
                serde_json::to_string(&fields).expect("normalized config"),
            ))
        }

        fn schema_objects(&self, config: &Value) -> Result<Option<Vec<SchemaObject>>, BackendError> {
            Ok(praxis_ai_store::responses_schema_objects_from_config(config))
        }

        fn namespace_key(&self, config: &Value) -> Result<Option<BackendNamespaceKey>, BackendError> {
            Ok(config
                .get("database_url")
                .and_then(Value::as_str)
                .map(BackendNamespaceKey::new))
        }

        async fn build(&self, _config: &Value) -> Result<ProvisionedBackend, BackendError> {
            Err(BackendError::Unavailable("offline test factory".to_owned()))
        }
    }

    /// Offline postgres factory: same keying as [`TestFactory`], distinct backend id.
    struct PostgresTestFactory;

    #[async_trait]
    impl StoreBackendFactory for PostgresTestFactory {
        fn backend_id(&self) -> &str {
            "postgres"
        }

        fn effective_key(&self, config: &Value) -> Result<EffectiveConfigKey, BackendError> {
            TestFactory.effective_key(config)
        }

        fn schema_objects(&self, config: &Value) -> Result<Option<Vec<SchemaObject>>, BackendError> {
            TestFactory.schema_objects(config)
        }

        fn namespace_key(&self, config: &Value) -> Result<Option<BackendNamespaceKey>, BackendError> {
            TestFactory.namespace_key(config)
        }

        async fn build(&self, config: &Value) -> Result<ProvisionedBackend, BackendError> {
            TestFactory.build(config).await
        }
    }

    /// Borrow the offline factories by backend id.
    fn factories() -> HashMap<&'static str, &'static dyn StoreBackendFactory> {
        let sqlite: &dyn StoreBackendFactory = &TestFactory;
        let postgres: &dyn StoreBackendFactory = &PostgresTestFactory;
        HashMap::from([("sqlite", sqlite), ("postgres", postgres)])
    }

    /// Minimal lifecycle reference for offline SQLite tests.
    fn reference(name: &str, url: &str) -> StoreRef {
        StoreRef {
            name: Arc::from(name),
            backend_id: Arc::from("sqlite"),
            config: json!({"database_url": url}),
        }
    }

    /// Minimal lifecycle reference for offline `PostgreSQL` coalesce tests.
    #[cfg(feature = "openai-conversations")]
    fn postgres_reference(name: &str, url: &str) -> StoreRef {
        StoreRef {
            name: Arc::from(name),
            backend_id: Arc::from("postgres"),
            config: json!({"database_url": url}),
        }
    }

    #[cfg(feature = "openai-files")]
    const FILES_FILTER: &str = "- filter: openai_files\n  catalog:\n    postgres:\n      database_url: postgres://u:p@127.0.0.1/db\n      tenant_quota_bytes: 1024\n  store:\n    s3:\n      cluster: s3\n      bucket: praxis-files\n      prefix: files/\n      region: us-east-1\n      multipart_lifecycle_configured: true\n      credentials:\n        access_key_id: { value: AKIA }\n        secret_access_key: { value: SECRET }\n";

    #[cfg(feature = "openai-files")]
    fn chain(yaml: &str) -> Vec<FilterEntry> {
        serde_yaml::from_str(yaml).expect("filter chain")
    }

    #[cfg(feature = "openai-files")]
    #[test]
    fn discovers_files_ref_with_defaults() {
        let filters = chain(FILES_FILTER);
        let chains = HashMap::from([("main", filters.as_slice())]);
        let roots = ["main".to_owned()];
        for refs in [
            discover_store_refs(&roots, &chains).expect("strict"),
            discover_store_refs_permissive(&roots, &chains),
        ] {
            assert_eq!(refs.len(), 1);
            assert_eq!(refs[0].name.as_ref(), FILE_CATALOG_NAME);
            assert_eq!(
                refs[0].backend_id.as_ref(),
                praxis_ai_store::POSTGRES_FILE_CATALOG_BACKEND_ID
            );
            assert!(refs[0].config.get("backend").is_none());
            assert_eq!(refs[0].config["files_table"], "openai_files");
        }
    }

    #[cfg(feature = "openai-files")]
    #[test]
    fn discovers_files_filter_in_nested_branch_chain() {
        let main = chain(
            "- filter: iterative_request_router\n  steps:\n    - filters:\n        - filter: openai_files\n          catalog:\n            postgres:\n              database_url: postgres://u:p@127.0.0.1/db\n              tenant_quota_bytes: 1\n          store:\n            s3:\n              cluster: s3\n              bucket: praxis-files\n              region: us-east-1\n              multipart_lifecycle_configured: true\n              credentials:\n                access_key_id: { value: AKIA }\n                secret_access_key: { value: SECRET }\n",
        );
        let named = chain(FILES_FILTER);
        let chains = HashMap::from([("main", main.as_slice()), ("named", named.as_slice())]);
        let roots = ["main".to_owned(), "named".to_owned()];
        assert_eq!(discover_store_refs(&roots, &chains).expect("strict").len(), 2);
    }

    #[cfg(feature = "openai-files")]
    #[test]
    fn invalid_files_config_is_strict_error_and_permissive_skip() {
        let filters = chain("- filter: openai_files\n  catalog:\n    postgres:\n      bogus: 1\n");
        let chains = HashMap::from([("main", filters.as_slice())]);
        let roots = ["main".to_owned()];
        assert!(discover_store_refs(&roots, &chains).is_err());
        assert!(discover_store_refs_permissive(&roots, &chains).is_empty());
    }

    /// Offline stand-in for the catalog factory: namespace comes from the config.
    #[cfg(feature = "openai-files")]
    struct FilesFactory;

    #[cfg(feature = "openai-files")]
    #[async_trait]
    impl StoreBackendFactory for FilesFactory {
        fn backend_id(&self) -> &str {
            praxis_ai_store::POSTGRES_FILE_CATALOG_BACKEND_ID
        }

        fn effective_key(&self, config: &Value) -> Result<EffectiveConfigKey, BackendError> {
            Ok(EffectiveConfigKey::new(config.to_string()))
        }

        fn namespace_key(&self, config: &Value) -> Result<Option<BackendNamespaceKey>, BackendError> {
            Ok(config["database_url"].as_str().map(BackendNamespaceKey::new))
        }

        fn schema_objects(&self, config: &Value) -> Result<Option<Vec<SchemaObject>>, BackendError> {
            Ok(config["files_table"].as_str().map(|t| {
                vec![
                    SchemaObject::new("files_table", t),
                    SchemaObject::new("files schema-version table", format!("{t}_schema_version")),
                    SchemaObject::new("files store-binding table", format!("{t}_store_binding")),
                    SchemaObject::new("files list index", format!("{t}_list_idx")),
                    SchemaObject::new("files expiry index", format!("{t}_expiry_idx")),
                    SchemaObject::new("files pending index", format!("{t}_pending_idx")),
                    SchemaObject::new("files lease index", format!("{t}_lease_idx")),
                ]
            }))
        }

        async fn build(&self, _config: &Value) -> Result<ProvisionedBackend, BackendError> {
            Err(BackendError::Unavailable("offline test factory".to_owned()))
        }
    }

    #[cfg(feature = "openai-files")]
    fn files_factories() -> HashMap<&'static str, &'static dyn StoreBackendFactory> {
        let files: &dyn StoreBackendFactory = &FilesFactory;
        let mut all = factories();
        all.insert(praxis_ai_store::POSTGRES_FILE_CATALOG_BACKEND_ID, files);
        all
    }

    #[cfg(feature = "openai-files")]
    fn files_ref(url: &str, table: &str, quota: u64) -> StoreRef {
        StoreRef {
            name: Arc::from(FILE_CATALOG_NAME),
            backend_id: Arc::from(praxis_ai_store::POSTGRES_FILE_CATALOG_BACKEND_ID),
            config: json!({
                "database_url": url,
                "files_table": table,
                "tenant_quota_bytes": quota,
                "store_id": "s3:praxis-files/files/",
            }),
        }
    }

    #[cfg(feature = "openai-files")]
    fn sql_ref(name: &str, url: &str, responses: &str, conversations: &str) -> StoreRef {
        let mut store_ref = reference(name, url);
        store_ref.config["responses_table"] = json!(responses);
        store_ref.config["conversations_table"] = json!(conversations);
        store_ref
    }

    #[cfg(feature = "openai-files")]
    #[test]
    fn files_table_colliding_with_other_store_tables_is_rejected() {
        for table in ["responses", "conversations"] {
            let plans = vec![vec![
                sql_ref("default", "a", "responses", "conversations"),
                files_ref("a", table, 1),
            ]];
            assert!(
                validate_cross_store_collisions(&plans, &files_factories()).is_err(),
                "files_table {table}"
            );
        }
    }

    #[cfg(feature = "openai-files")]
    #[test]
    fn files_table_shadowing_generated_names_is_rejected_both_ways() {
        let plans = vec![vec![
            sql_ref("default", "a", "responses", "conv"),
            files_ref("a", "responses_events", 1),
        ]];
        assert!(validate_cross_store_collisions(&plans, &files_factories()).is_err());
        let plans = vec![vec![
            sql_ref("default", "a", "files_store_binding", "conv"),
            files_ref("a", "files", 1),
        ]];
        assert!(validate_cross_store_collisions(&plans, &files_factories()).is_err());
        assert!(validate_sql_namespace_collisions(&plans, &files_factories()).is_err());
        let own = vec![vec![files_ref("a", "files", 1)]];
        validate_sql_namespace_collisions(&own, &files_factories()).expect("generated names are distinct");
    }

    #[cfg(feature = "openai-files")]
    #[test]
    fn files_table_on_a_different_database_is_accepted() {
        let plans = vec![vec![
            sql_ref("default", "a", "responses", "conversations"),
            files_ref("b", "responses", 1),
        ]];
        validate_cross_store_collisions(&plans, &files_factories()).expect("distinct namespaces");
        validate_sql_namespace_collisions(&plans, &files_factories()).expect("distinct namespaces");
    }

    #[cfg(feature = "openai-files")]
    #[test]
    fn identical_files_refs_deduplicate() {
        let mut refs = vec![files_ref("a", "f", 1), files_ref("a", "f", 1)];
        deduplicate_refs("test", &mut refs, &files_factories()).expect("identical");
        assert_eq!(refs.len(), 1);
    }

    #[cfg(feature = "openai-files")]
    #[test]
    fn files_quota_conflict_across_plans_is_rejected() {
        let factories = files_factories();
        let plans = vec![vec![files_ref("a", "f", 1)], vec![files_ref("a", "f", 2)]];
        let error = validate_files_catalog_conflicts(&plans, &factories).expect_err("quota conflict");
        assert!(error.to_string().contains("tenant_quota_bytes"));
        for other in [files_ref("a", "f", 1), files_ref("a", "g", 2), files_ref("b", "f", 2)] {
            let plans = vec![vec![files_ref("a", "f", 1)], vec![other]];
            validate_files_catalog_conflicts(&plans, &factories).expect("compatible");
        }
    }

    #[cfg(feature = "openai-files")]
    #[test]
    fn files_store_conflict_across_plans_is_rejected() {
        let factories = files_factories();
        let mut other = files_ref("a", "f", 1);
        other.config["store_id"] = json!("s3:other-bucket/files/");
        let plans = vec![vec![files_ref("a", "f", 1)], vec![other.clone()]];
        let error = validate_files_catalog_conflicts(&plans, &factories).expect_err("store conflict");
        assert!(error.to_string().contains("store bucket or prefix"), "{error}");
        // A different table or database is a different catalog, so its binding is its own.
        other.config["files_table"] = json!("g");
        let plans = vec![vec![files_ref("a", "f", 1)], vec![other.clone()]];
        validate_files_catalog_conflicts(&plans, &factories).expect("other table");
        other.config["files_table"] = json!("f");
        other.config["database_url"] = json!("b");
        let plans = vec![vec![files_ref("a", "f", 1)], vec![other]];
        validate_files_catalog_conflicts(&plans, &factories).expect("other database");
    }
}
